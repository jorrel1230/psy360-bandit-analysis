#!/usr/bin/env python3
"""
Fit softmax and epsilon-greedy models to bandit task data.

Computes value estimates, fits parameters, and compares models using AIC/BIC.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from scipy.optimize import minimize


def compute_value_estimates(choices: List[int], payoffs: List[float], n_arms: int = 6) -> np.ndarray:
    """
    Compute running value estimates for each arm using incremental mean update.
    
    Args:
        choices: Array of arm choices (1-indexed, e.g., [1,2,3,5,5,5,...])
        payoffs: Array of rewards received on each trial
        n_arms: Number of available arms (default: 6)
    
    Returns:
        Q_history: Array of shape [n_trials+1, n_arms]
        Q_history[t] contains value estimates BEFORE trial t
    """
    n_trials = len(choices)
    Q = np.zeros(n_arms)  # Value estimates
    N = np.zeros(n_arms)  # Pull counts
    Q_history = [Q.copy()]  # Start with initial values (all zeros)
    
    for t in range(n_trials):
        arm = choices[t] - 1  # Convert to 0-indexed
        reward = payoffs[t]
        
        # Update count and value estimate
        N[arm] += 1
        Q[arm] += (reward - Q[arm]) / N[arm]  # Incremental mean
        
        # Store values BEFORE next trial
        Q_history.append(Q.copy())
    
    return np.array(Q_history)


def softmax_probs(Q: np.ndarray, beta: float) -> np.ndarray:
    """
    Compute softmax choice probabilities.
    
    Args:
        Q: Value estimates for each arm
        beta: Temperature parameter (higher = more random)
    
    Returns:
        Probability distribution over arms
    """
    if beta <= 0:
        return np.ones(len(Q)) / len(Q)  # Uniform if invalid beta
    
    exp_vals = np.exp(Q / beta)
    return exp_vals / np.sum(exp_vals)


def epsilon_greedy_probs(Q: np.ndarray, epsilon: float) -> np.ndarray:
    """
    Compute epsilon-greedy choice probabilities.
    
    Args:
        Q: Value estimates for each arm
        epsilon: Probability of random exploration
    
    Returns:
        Probability distribution over arms
    """
    n_arms = len(Q)
    probs = np.ones(n_arms) * epsilon / n_arms
    probs[np.argmax(Q)] += (1 - epsilon)
    return probs


def compute_ucb_values(Q: np.ndarray, N: np.ndarray, c: float, t: int) -> np.ndarray:
    """
    Compute UCB values for each arm.
    
    Args:
        Q: Array of value estimates for each arm
        N: Array of pull counts for each arm
        c: Exploration bonus coefficient
        t: Current trial number
    
    Returns:
        UCB values for each arm
    """
    # Avoid division by zero
    N_safe = np.maximum(N, 1e-10)
    
    # UCB = exploitation + exploration bonus
    exploration_bonus = c * np.sqrt(np.log(max(t, 1)) / N_safe)
    ucb_values = Q + exploration_bonus
    
    # Unpulled arms get infinite UCB (must try everything once)
    ucb_values[N == 0] = np.inf
    
    return ucb_values


def ucb_choice_probs(Q: np.ndarray, N: np.ndarray, c: float, t: int, n_arms: int, temperature: float = 0.1) -> np.ndarray:
    """
    Compute choice probabilities under UCB.
    
    Uses softmax over UCB values to make likelihood sensitive to c parameter.
    Temperature parameter controls how deterministic (lower = more deterministic).
    """
    ucb_values = compute_ucb_values(Q, N, c, t)
    
    # Handle infinite values (unpulled arms) - give them very high but finite value
    # Use a more reasonable offset to prevent overflow when divided by temperature
    if np.any(np.isinf(ucb_values)):
        max_finite = np.max(ucb_values[~np.isinf(ucb_values)]) if np.any(~np.isinf(ucb_values)) else 0
        # Use smaller offset to prevent overflow: max + (temperature * 50) ensures exp doesn't overflow
        offset = max_finite + (temperature * 50)
        ucb_values = np.where(np.isinf(ucb_values), offset, ucb_values)
    
    # Use log-sum-exp trick for numerical stability
    # Subtract max before exp to prevent overflow
    ucb_scaled = ucb_values / temperature
    max_ucb_scaled = np.max(ucb_scaled)
    exp_ucb = np.exp(ucb_scaled - max_ucb_scaled)
    probs = exp_ucb / np.sum(exp_ucb)
    
    return probs


def neg_log_likelihood_softmax(beta: float, choices: List[int], Q_history: np.ndarray) -> float:
    """
    Compute negative log-likelihood for softmax model.
    
    Args:
        beta: Temperature parameter
        choices: Array of arm choices (1-indexed)
        Q_history: Value estimates history [n_trials+1, n_arms]
    
    Returns:
        Negative log-likelihood
    """
    if beta <= 0:
        return np.inf
    
    nll = 0.0
    for t in range(len(choices)):
        Q_t = Q_history[t]  # Values at trial t (BEFORE choice)
        probs = softmax_probs(Q_t, beta)
        prob_chosen = probs[choices[t] - 1]  # Probability of actual choice
        
        if prob_chosen > 0:
            nll -= np.log(prob_chosen)
        else:
            nll += 100  # Penalty for impossible choices
    
    return nll


def neg_log_likelihood_epsilon(epsilon: float, choices: List[int], Q_history: np.ndarray) -> float:
    """
    Compute negative log-likelihood for epsilon-greedy model.
    
    Args:
        epsilon: Exploration parameter
        choices: Array of arm choices (1-indexed)
        Q_history: Value estimates history [n_trials+1, n_arms]
    
    Returns:
        Negative log-likelihood
    """
    if epsilon < 0 or epsilon > 1:
        return np.inf
    
    nll = 0.0
    for t in range(len(choices)):
        Q_t = Q_history[t]  # Values at trial t (BEFORE choice)
        probs = epsilon_greedy_probs(Q_t, epsilon)
        prob_chosen = probs[choices[t] - 1]  # Probability of actual choice
        
        if prob_chosen > 0:
            nll -= np.log(prob_chosen)
        else:
            nll += 100  # Penalty for impossible choices
    
    return nll


def neg_log_likelihood_ucb(c: float, choices: List[int], payoffs: List[float], n_arms: int = 6) -> float:
    """
    Compute negative log-likelihood for UCB model.
    
    Args:
        c: Exploration bonus coefficient (parameter to optimize)
        choices: Array of chosen arms (1-indexed)
        payoffs: Array of rewards received
        n_arms: Number of arms
    
    Returns:
        Negative log-likelihood
    """
    if c <= 0:
        return np.inf
    
    n_trials = len(choices)
    
    # Initialize value estimates and counts
    Q = np.zeros(n_arms)
    N = np.zeros(n_arms)
    
    nll = 0.0
    
    for t in range(n_trials):
        # Compute UCB choice probabilities given current state
        # Use small temperature to make it mostly deterministic but still sensitive to c
        probs = ucb_choice_probs(Q, N, c, t, n_arms, temperature=0.1)
        
        # Get probability of actual choice
        chosen_arm = choices[t] - 1  # Convert to 0-indexed
        prob_chosen = probs[chosen_arm]
        
        # Add to negative log-likelihood
        if prob_chosen > 0:
            nll -= np.log(prob_chosen)
        else:
            nll += 100  # Large penalty for impossible choices
        
        # Update value estimates (incremental mean)
        reward = payoffs[t]
        N[chosen_arm] += 1
        Q[chosen_arm] += (reward - Q[chosen_arm]) / N[chosen_arm]
    
    return nll


def fit_softmax(choices: List[int], Q_history: np.ndarray) -> Dict[str, Any]:
    """Fit softmax model and return results"""
    result = minimize(
        neg_log_likelihood_softmax,
        x0=[1.0],  # Initial beta
        args=(choices, Q_history),
        bounds=[(0.01, 100)],
        method='L-BFGS-B'
    )
    
    if result.success:
        beta_opt = result.x[0]
        nll = result.fun
        return {
            "beta": float(beta_opt),
            "nll": float(nll),
            "success": True
        }
    else:
        return {
            "beta": None,
            "nll": np.inf,
            "success": False,
            "error": str(result.message)
        }


def fit_epsilon_greedy(choices: List[int], Q_history: np.ndarray) -> Dict[str, Any]:
    """Fit epsilon-greedy model and return results"""
    result = minimize(
        neg_log_likelihood_epsilon,
        x0=[0.1],  # Initial epsilon
        args=(choices, Q_history),
        bounds=[(0.001, 0.99)],
        method='L-BFGS-B'
    )
    
    if result.success:
        epsilon_opt = result.x[0]
        nll = result.fun
        return {
            "epsilon": float(epsilon_opt),
            "nll": float(nll),
            "success": True
        }
    else:
        return {
            "epsilon": None,
            "nll": np.inf,
            "success": False,
            "error": str(result.message)
        }


def fit_ucb(choices: List[int], payoffs: List[float], n_arms: int = 6) -> Dict[str, Any]:
    """Fit UCB model and return results"""
    result = minimize(
        neg_log_likelihood_ucb,
        x0=[1.0],  # Initial guess for c
        args=(choices, payoffs, n_arms),
        bounds=[(0.01, 10)],  # c must be positive, upper bound prevents overfitting
        method='L-BFGS-B'
    )
    
    if result.success:
        c_opt = result.x[0]
        nll = result.fun
        return {
            "c": float(c_opt),
            "nll": float(nll),
            "success": True
        }
    else:
        return {
            "c": None,
            "nll": np.inf,
            "success": False,
            "error": str(result.message)
        }


def load_all_data(data_dir: Path) -> List[Dict[str, Any]]:
    """Load all LLM and human data files"""
    data_dir = Path(data_dir)
    all_data = []
    
    # Load LLM data
    llm_dir = data_dir / "llm"
    if llm_dir.exists():
        for condition_dir in llm_dir.iterdir():
            if not condition_dir.is_dir():
                continue
            
            for json_file in condition_dir.glob("*.json"):
                with open(json_file) as f:
                    data = json.load(f)
                
                all_data.append({
                    "participant_id": data["participant_id"],
                    "participant_type": "llm",
                    "model_name": data.get("model_name"),
                    "condition": data.get("metadata", {}).get("experimental_condition", condition_dir.name),
                    "temperature": data.get("metadata", {}).get("temperature"),
                    "thinking": data.get("metadata", {}).get("thinking", False),
                    "choices": data["choices"],
                    "payoffs": data["payoffs"],
                    "total_trials": data["total_trials"]
                })
    
    # Load human data
    human_dir = data_dir / "human"
    if human_dir.exists():
        for json_file in human_dir.glob("*.json"):
            with open(json_file) as f:
                data = json.load(f)
            
            all_data.append({
                "participant_id": data["participant_id"],
                "participant_type": "human",
                "model_name": None,
                "condition": "neutral",  # Humans only have neutral condition
                "temperature": None,
                "thinking": False,
                "choices": data["choices"],
                "payoffs": data["payoffs"],
                "total_trials": data["total_trials"]
            })
    
    return all_data


def fit_participant(participant_data: Dict[str, Any]) -> Dict[str, Any]:
    """Fit all three models (softmax, epsilon-greedy, UCB) to a single participant"""
    choices = participant_data["choices"]
    payoffs = participant_data["payoffs"]
    n_trials = participant_data["total_trials"]
    
    # Compute value estimates
    Q_history = compute_value_estimates(choices, payoffs, n_arms=6)
    
    # Fit softmax
    softmax_result = fit_softmax(choices, Q_history)
    
    # Fit epsilon-greedy
    epsilon_result = fit_epsilon_greedy(choices, Q_history)
    
    # Fit UCB
    ucb_result = fit_ucb(choices, payoffs, n_arms=6)
    
    # Compute AIC and BIC
    n_params_softmax = 1  # beta
    n_params_epsilon = 1  # epsilon
    n_params_ucb = 1  # c
    
    aic_softmax = 2 * softmax_result["nll"] + 2 * n_params_softmax
    bic_softmax = 2 * softmax_result["nll"] + n_params_softmax * np.log(n_trials)
    
    aic_epsilon = 2 * epsilon_result["nll"] + 2 * n_params_epsilon
    bic_epsilon = 2 * epsilon_result["nll"] + n_params_epsilon * np.log(n_trials)
    
    aic_ucb = 2 * ucb_result["nll"] + 2 * n_params_ucb
    bic_ucb = 2 * ucb_result["nll"] + n_params_ucb * np.log(n_trials)
    
    # Determine best model (lowest negative log-likelihood)
    # Since all models have the same number of parameters and all participants have the same number of trials,
    # BIC would be equivalent to NLL, so we use NLL directly for simplicity
    nll_values = {
        "softmax": softmax_result["nll"],
        "epsilon_greedy": epsilon_result["nll"],
        "ucb": ucb_result["nll"]
    }
    best_model = min(nll_values, key=nll_values.get)
    
    return {
        "participant_id": participant_data["participant_id"],
        "participant_type": participant_data["participant_type"],
        "model_name": participant_data.get("model_name"),
        "condition": participant_data.get("condition"),
        "temperature": participant_data.get("temperature"),
        "thinking": participant_data.get("thinking", False),
        "beta": softmax_result["beta"],
        "epsilon": epsilon_result["epsilon"],
        "c": ucb_result["c"],
        "nll_softmax": softmax_result["nll"],
        "nll_epsilon": epsilon_result["nll"],
        "nll_ucb": ucb_result["nll"],
        "aic_softmax": aic_softmax,
        "aic_epsilon": aic_epsilon,
        "aic_ucb": aic_ucb,
        "bic_softmax": bic_softmax,
        "bic_epsilon": bic_epsilon,
        "bic_ucb": bic_ucb,
        "best_model": best_model,
        "softmax_success": softmax_result["success"],
        "epsilon_success": epsilon_result["success"],
        "ucb_success": ucb_result["success"]
    }


def main():
    """Main entry point"""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    
    data_dir = project_root / "analysis" / "data"
    output_dir = project_root / "analysis" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Fitting Bandit Models")
    print("=" * 60)
    
    # Load all data
    print("Loading data...")
    all_data = load_all_data(data_dir)
    print(f"  Loaded {len(all_data)} participants")
    
    # Fit models
    print("Fitting models...")
    results = {}
    failed = 0
    
    for i, participant_data in enumerate(all_data, 1):
        participant_id = participant_data["participant_id"]
        print(f"  [{i}/{len(all_data)}] Fitting {participant_id}...", end=" ")
        
        try:
            result = fit_participant(participant_data)
            results[participant_id] = result
            
            # Convert numpy types to native Python types for JSON
            for key, value in result.items():
                if isinstance(value, (np.integer, np.floating)):
                    result[key] = float(value) if isinstance(value, np.floating) else int(value)
                elif isinstance(value, np.ndarray):
                    result[key] = value.tolist()
            
            print(f"✓ ({result['best_model']})")
        except Exception as e:
            print(f"✗ ERROR: {e}")
            failed += 1
    
    # Save results
    output_file = output_dir / "fitted_models.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print()
    print("=" * 60)
    print(f"Summary: Fitted {len(results)} participants, {failed} failed")
    print(f"Results saved to: {output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()

