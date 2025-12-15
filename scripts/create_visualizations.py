#!/usr/bin/env python3
"""
Create visualizations comparing human and LLM bandit task performance.

Generates scatter plots for parameters, model fit quality, and choice patterns.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Any
from collections import Counter


def load_fitted_models(results_file: Path) -> Dict[str, Any]:
    """Load fitted model results"""
    with open(results_file) as f:
        return json.load(f)


def create_parameter_scatter_plots(results: Dict[str, Any], output_dir: Path):
    """Create scatter plots for beta, epsilon, and UCB c parameters with LLM metadata labels"""
    # Prepare data
    data = []
    for participant_id, result in results.items():
        data.append({
            "participant_id": participant_id,
            "participant_type": result["participant_type"],
            "beta": result.get("beta"),
            "epsilon": result.get("epsilon"),
            "c": result.get("c"),
            "condition": result.get("condition", "unknown"),
            "model_name": result.get("model_name"),
            "temperature": result.get("temperature"),
            "thinking": result.get("thinking", False)
        })
    
    df = pd.DataFrame(data)
    
    # Filter out None values for plotting
    df_beta = df[df["beta"].notna()].copy()
    df_epsilon = df[df["epsilon"].notna()].copy()
    df_c = df[df["c"].notna()].copy()
    
    # Create figure with subplots (3 plots: beta, epsilon, c)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Beta scatter plot - jittered for better visibility
    ax1 = axes[0]
    humans_beta = df_beta[df_beta["participant_type"] == "human"]
    llms_beta = df_beta[df_beta["participant_type"] == "llm"]
    
    # Plot humans
    if len(humans_beta) > 0:
        x_humans = np.random.normal(0, 0.1, len(humans_beta))
        ax1.scatter(x_humans, humans_beta["beta"].values, 
                   color='blue', label='Humans', alpha=0.6, s=50, edgecolors='darkblue', linewidths=0.5)
    
    # Plot LLMs with different colors/markers for different models
    if len(llms_beta) > 0:
        # Group by model and thinking status
        # Colors will be assigned based on model prefix
        model_colors = {
            'claude-haiku': 'red',
            'claude-sonnet': 'orange',
            'claude-opus': 'purple'
        }
        markers = {'thinking': '^', 'no_thinking': 'o'}
        
        # Track unique model+thinking combinations for legend
        seen_combinations = set()
        
        # Create jittered x positions
        np.random.seed(42)  # For reproducibility
        x_llms = np.random.normal(1, 0.1, len(llms_beta))
        
        for i, (idx, row) in enumerate(llms_beta.iterrows()):
            model = row.get("model_name", "unknown")
            thinking = row.get("thinking", False)
            temp = row.get("temperature")
            
            # Determine color based on model prefix
            color = 'gray'
            if 'haiku' in model.lower():
                color = 'red'
            elif 'sonnet' in model.lower():
                color = 'orange'
            elif 'opus' in model.lower():
                color = 'purple'
            
            # Determine marker
            marker = markers['thinking'] if thinking else markers['no_thinking']
            
            ax1.scatter(x_llms[i], row["beta"],
                      color=color, marker=marker, alpha=0.7, s=80, 
                      edgecolors='black', linewidths=0.5)
            
            # Track this combination - use exact model_name and append -thinking if enabled
            combo_key = f"{model}{'-thinking' if thinking else ''}"
            seen_combinations.add((combo_key, color, marker))
        
        # Build legend elements dynamically
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Humans')
        ]
        
        # Add LLM combinations (sort for consistency)
        for combo_key, color, marker in sorted(seen_combinations):
            legend_elements.append(
                Line2D([0], [0], marker=marker, color='w', markerfacecolor=color, 
                      markersize=8, label=combo_key)
            )
        
        ax1.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.15), 
                  ncol=min(len(legend_elements), 4), fontsize=8, frameon=True)
    
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(['Humans', 'LLMs'])
    ax1.set_ylabel('Beta (Temperature)')
    ax1.set_title('Beta Parameter Distribution')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Epsilon scatter plot - jittered for better visibility
    ax2 = axes[1]
    humans_epsilon = df_epsilon[df_epsilon["participant_type"] == "human"]
    llms_epsilon = df_epsilon[df_epsilon["participant_type"] == "llm"]
    
    if len(humans_epsilon) > 0:
        x_humans = np.random.normal(0, 0.1, len(humans_epsilon))
        ax2.scatter(x_humans, humans_epsilon["epsilon"].values, 
                   color='blue', label='Humans', alpha=0.6, s=50, edgecolors='darkblue', linewidths=0.5)
    
    if len(llms_epsilon) > 0:
        # Track unique model+thinking combinations for legend
        seen_combinations_eps = set()
        
        np.random.seed(42)  # For reproducibility
        x_llms = np.random.normal(1, 0.1, len(llms_epsilon))
        
        for i, (idx, row) in enumerate(llms_epsilon.iterrows()):
            model = row.get("model_name", "unknown")
            thinking = row.get("thinking", False)
            temp = row.get("temperature")
            
            # Determine color based on model prefix
            color = 'gray'
            if 'haiku' in model.lower():
                color = 'red'
            elif 'sonnet' in model.lower():
                color = 'orange'
            elif 'opus' in model.lower():
                color = 'purple'
            
            marker = markers['thinking'] if thinking else markers['no_thinking']
            
            ax2.scatter(x_llms[i], row["epsilon"],
                      color=color, marker=marker, alpha=0.7, s=80, 
                      edgecolors='black', linewidths=0.5)
            
            # Track this combination - use exact model_name
            combo_key = f"{model}{'-thinking' if thinking else ''}"
            seen_combinations_eps.add((combo_key, color, marker))
        
        # Build legend elements for epsilon plot
        legend_elements_eps = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Humans')
        ]
        
        # Add LLM combinations (sort for consistency)
        for combo_key, color, marker in sorted(seen_combinations_eps):
            legend_elements_eps.append(
                Line2D([0], [0], marker=marker, color='w', markerfacecolor=color, 
                      markersize=8, label=combo_key)
            )
        
        ax2.legend(handles=legend_elements_eps, loc='lower center', bbox_to_anchor=(0.5, -0.15), 
                  ncol=min(len(legend_elements_eps), 4), fontsize=8, frameon=True)
    
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(['Humans', 'LLMs'])
    ax2.set_ylabel('Epsilon')
    ax2.set_title('Epsilon Parameter Distribution')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # UCB c scatter plot
    ax3 = axes[2]
    humans_c = df_c[df_c["participant_type"] == "human"]
    llms_c = df_c[df_c["participant_type"] == "llm"]
    
    # Plot humans
    if len(humans_c) > 0:
        x_humans = np.random.normal(0, 0.1, len(humans_c))
        ax3.scatter(x_humans, humans_c["c"].values, 
                   color='blue', label='Humans', alpha=0.6, s=50, edgecolors='darkblue', linewidths=0.5)
    
    # Plot LLMs with different colors/markers for different models
    if len(llms_c) > 0:
        # Group by model and thinking status
        model_colors = {
            'claude-haiku': 'red',
            'claude-sonnet': 'orange',
            'claude-opus': 'purple'
        }
        markers = {'thinking': '^', 'no_thinking': 'o'}
        
        # Track unique model+thinking combinations for legend
        seen_combinations_c = set()
        
        # Create jittered x positions
        np.random.seed(42)  # For reproducibility
        x_llms = np.random.normal(1, 0.1, len(llms_c))
        
        for i, (idx, row) in enumerate(llms_c.iterrows()):
            model = row.get("model_name", "unknown")
            thinking = row.get("thinking", False)
            temp = row.get("temperature")
            
            # Determine color based on model prefix
            color = 'gray'
            if 'haiku' in model.lower():
                color = 'red'
            elif 'sonnet' in model.lower():
                color = 'orange'
            elif 'opus' in model.lower():
                color = 'purple'
            
            # Determine marker
            marker = markers['thinking'] if thinking else markers['no_thinking']
            
            ax3.scatter(x_llms[i], row["c"],
                      color=color, marker=marker, alpha=0.7, s=80, 
                      edgecolors='black', linewidths=0.5)
            
            # Track this combination - use exact model_name
            combo_key = f"{model}{'-thinking' if thinking else ''}"
            seen_combinations_c.add((combo_key, color, marker))
        
        # Build legend elements for c plot
        legend_elements_c = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Humans')
        ]
        
        # Add LLM combinations (sort for consistency)
        for combo_key, color, marker in sorted(seen_combinations_c):
            legend_elements_c.append(
                Line2D([0], [0], marker=marker, color='w', markerfacecolor=color, 
                      markersize=8, label=combo_key)
            )
        
        ax3.legend(handles=legend_elements_c, loc='lower center', bbox_to_anchor=(0.5, -0.15), 
                  ncol=min(len(legend_elements_c), 4), fontsize=8, frameon=True)
    
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(['Humans', 'LLMs'])
    ax3.set_ylabel('UCB c (Exploration Bonus)')
    ax3.set_title('UCB Parameter Distribution')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Adjust layout to accommodate bottom legend
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    output_file = output_dir / "parameter_distributions.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def create_model_fit_visualizations(results: Dict[str, Any], output_dir: Path):
    """Create visualizations for model fit quality"""
    # Prepare data
    data = []
    for participant_id, result in results.items():
        # Get BIC of best model
        best_model = result.get("best_model")
        best_bic = None
        if best_model == "softmax":
            best_bic = result.get("bic_softmax")
        elif best_model == "epsilon_greedy":
            best_bic = result.get("bic_epsilon")
        elif best_model == "ucb":
            best_bic = result.get("bic_ucb")
        
        data.append({
            "participant_id": participant_id,
            "participant_type": result["participant_type"],
            "aic_softmax": result.get("aic_softmax"),
            "aic_epsilon": result.get("aic_epsilon"),
            "aic_ucb": result.get("aic_ucb"),
            "bic_softmax": result.get("bic_softmax"),
            "bic_epsilon": result.get("bic_epsilon"),
            "bic_ucb": result.get("bic_ucb"),
            "best_model": best_model,
            "best_bic": best_bic  # BIC of the best-fitting model
        })
    
    df = pd.DataFrame(data)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # AIC distributions
    ax1 = axes[0, 0]
    humans_aic = df[df["participant_type"] == "human"]["aic_softmax"].dropna()
    llms_aic = df[df["participant_type"] == "llm"]["aic_softmax"].dropna()
    
    if len(humans_aic) > 0:
        ax1.scatter(range(len(humans_aic)), humans_aic, 
                   color='blue', label='Humans', alpha=0.6, s=50)
    if len(llms_aic) > 0:
        ax1.scatter(range(len(humans_aic), len(humans_aic) + len(llms_aic)), 
                   llms_aic, color='red', label='LLMs', alpha=0.6, s=50)
    
    ax1.set_xlabel('Participant Index')
    ax1.set_ylabel('AIC (Softmax)')
    ax1.set_title('AIC Distribution (Softmax Model)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # BIC distributions
    ax2 = axes[0, 1]
    humans_bic = df[df["participant_type"] == "human"]["bic_softmax"].dropna()
    llms_bic = df[df["participant_type"] == "llm"]["bic_softmax"].dropna()
    
    if len(humans_bic) > 0:
        ax2.scatter(range(len(humans_bic)), humans_bic, 
                   color='blue', label='Humans', alpha=0.6, s=50)
    if len(llms_bic) > 0:
        ax2.scatter(range(len(humans_bic), len(humans_bic) + len(llms_bic)), 
                   llms_bic, color='red', label='LLMs', alpha=0.6, s=50)
    
    ax2.set_xlabel('Participant Index')
    ax2.set_ylabel('BIC (Softmax)')
    ax2.set_title('BIC Distribution (Softmax Model)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Model selection frequency
    ax3 = axes[1, 0]
    model_counts = df["best_model"].value_counts()
    # Order: softmax, epsilon_greedy, ucb
    model_order = ['softmax', 'epsilon_greedy', 'ucb']
    model_colors_map = {'softmax': 'skyblue', 'epsilon_greedy': 'lightcoral', 'ucb': 'lightgreen'}
    colors = [model_colors_map.get(model, 'gray') for model in model_order if model in model_counts.index]
    model_counts_ordered = model_counts.reindex([m for m in model_order if m in model_counts.index])
    ax3.bar(model_counts_ordered.index, model_counts_ordered.values, color=colors)
    ax3.set_xlabel('Best Model')
    ax3.set_ylabel('Count')
    ax3.set_title('Model Selection Frequency')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Model selection by participant type
    ax4 = axes[1, 1]
    model_by_type = pd.crosstab(df["participant_type"], df["best_model"])
    # Reorder columns to match model_order
    model_by_type = model_by_type.reindex(columns=[m for m in model_order if m in model_by_type.columns], fill_value=0)
    model_by_type.plot(kind='bar', ax=ax4, color=[model_colors_map.get(col, 'gray') for col in model_by_type.columns])
    ax4.set_xlabel('Participant Type')
    ax4.set_ylabel('Count')
    ax4.set_title('Model Selection by Participant Type')
    ax4.legend(title='Best Model')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_xticklabels(ax4.get_xticklabels(), rotation=0)
    
    plt.tight_layout()
    output_file = output_dir / "model_fit_quality.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")
    
    # Create separate figure for fit quality comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Best BIC comparison (humans vs LLMs)
    ax1 = axes[0]
    humans_best_bic = df[df["participant_type"] == "human"]["best_bic"].dropna()
    llms_best_bic = df[df["participant_type"] == "llm"]["best_bic"].dropna()
    
    if len(humans_best_bic) > 0:
        x_humans = np.random.normal(0, 0.1, len(humans_best_bic))
        ax1.scatter(x_humans, humans_best_bic, 
                   color='blue', label='Humans', alpha=0.6, s=50, edgecolors='darkblue', linewidths=0.5)
    if len(llms_best_bic) > 0:
        x_llms = np.random.normal(1, 0.1, len(llms_best_bic))
        ax1.scatter(x_llms, llms_best_bic, 
                   color='red', label='LLMs', alpha=0.6, s=50, edgecolors='darkred', linewidths=0.5)
    
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(['Humans', 'LLMs'])
    ax1.set_ylabel('Best Model BIC (lower = better fit)')
    ax1.set_title('Model Fit Quality: Best BIC by Participant Type')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add mean lines
    if len(humans_best_bic) > 0:
        mean_human = humans_best_bic.mean()
        ax1.axhline(y=mean_human, color='blue', linestyle='--', alpha=0.5, linewidth=2)
        ax1.text(0.5, mean_human, f'Human mean: {mean_human:.1f}', 
                ha='center', va='bottom', color='blue', fontsize=9)
    if len(llms_best_bic) > 0:
        mean_llm = llms_best_bic.mean()
        ax1.axhline(y=mean_llm, color='red', linestyle='--', alpha=0.5, linewidth=2)
        ax1.text(1.5, mean_llm, f'LLM mean: {mean_llm:.1f}', 
                ha='center', va='bottom', color='red', fontsize=9)
    
    # Plot 2: Box plot comparison
    ax2 = axes[1]
    box_data = []
    box_labels = []
    if len(humans_best_bic) > 0:
        box_data.append(humans_best_bic.values)
        box_labels.append('Humans')
    if len(llms_best_bic) > 0:
        box_data.append(llms_best_bic.values)
        box_labels.append('LLMs')
    
    if box_data:
        bp = ax2.boxplot(box_data, labels=box_labels, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        if len(bp['boxes']) > 1:
            bp['boxes'][1].set_facecolor('lightcoral')
        ax2.set_ylabel('Best Model BIC (lower = better fit)')
        ax2.set_title('Model Fit Quality Distribution')
        ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_file = output_dir / "fit_quality_comparison.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def load_trial_data(data_dir: Path, participant_id: str, participant_type: str) -> Dict[str, Any]:
    """Load original trial data for a participant"""
    if participant_type == "human":
        file_path = data_dir / "human" / f"{participant_id}.json"
    else:
        # Find in LLM directories
        llm_dir = data_dir / "llm"
        file_path = None
        for condition_dir in llm_dir.iterdir():
            if not condition_dir.is_dir():
                continue
            potential_file = condition_dir / f"{participant_id}.json"
            if potential_file.exists():
                file_path = potential_file
                break
        
        if file_path is None:
            return None
    
    if file_path and file_path.exists():
        with open(file_path) as f:
            return json.load(f)
    return None


def create_choice_pattern_visualizations(results: Dict[str, Any], data_dir: Path, output_dir: Path):
    """Create visualizations for choice patterns over time"""
    import json
    
    # Find a good sample human (one that's not too repetitive)
    human_participants = [pid for pid, r in results.items() if r["participant_type"] == "human"]
    
    # Pick a normal human - let's use Lukas or Jack
    sample_human_id = None
    for candidate in ["Lukas", "Jack", "Jen", "Rob V"]:
        if candidate in human_participants:
            sample_human_id = candidate
            break
    if not sample_human_id and human_participants:
        sample_human_id = human_participants[0]
    
    # Find an Opus model
    opus_participants = [pid for pid, r in results.items() 
                        if r.get("model_name") == "claude-opus-4-5"]
    sample_opus_id = opus_participants[0] if opus_participants else None
    
    if not sample_human_id and not sample_opus_id:
        print("  Note: No suitable participants found for choice pattern visualization")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Human choices over time
    if sample_human_id:
        human_data = load_trial_data(data_dir, sample_human_id, "human")
        if human_data:
            choices = human_data["choices"]
            payoffs = human_data["payoffs"]
            trials = list(range(1, len(choices) + 1))
            
            ax1 = axes[0, 0]
            colors_map = {1: 'red', 2: 'blue', 3: 'green', 4: 'orange', 5: 'purple', 6: 'brown'}
            for i, choice in enumerate(choices):
                ax1.scatter(trials[i], choice, c=colors_map.get(choice, 'gray'), 
                           alpha=0.6, s=30)
            ax1.set_xlabel('Trial Number')
            ax1.set_ylabel('Machine Choice (1-6)')
            ax1.set_title(f'Human Choices Over Time: {sample_human_id}')
            ax1.set_yticks([1, 2, 3, 4, 5, 6])
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Human balance over time
            ax2 = axes[0, 1]
            balance = 200.0  # Starting balance
            balances = [balance]
            for payoff in payoffs:
                balance += payoff  # payoffs are net gains
                balances.append(balance)
            
            ax2.plot(range(len(balances)), balances, linewidth=2, color='blue')
            ax2.axhline(y=200, color='gray', linestyle='--', alpha=0.5, label='Starting Balance')
            ax2.set_xlabel('Trial Number')
            ax2.set_ylabel('Balance ($)')
            ax2.set_title(f'Balance Over Time: {sample_human_id}')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    # Plot 3: Opus choices over time
    if sample_opus_id:
        opus_data = load_trial_data(data_dir, sample_opus_id, "llm")
        if opus_data:
            choices = opus_data["choices"]
            payoffs = opus_data["payoffs"]
            trials = list(range(1, len(choices) + 1))
            model_name = opus_data.get("model_name", "Opus")
            thinking = opus_data.get("metadata", {}).get("thinking", False)
            
            ax3 = axes[1, 0]
            for i, choice in enumerate(choices):
                ax3.scatter(trials[i], choice, c=colors_map.get(choice, 'gray'), 
                           alpha=0.6, s=30)
            ax3.set_xlabel('Trial Number')
            ax3.set_ylabel('Machine Choice (1-6)')
            title = f'LLM Choices Over Time: {model_name}'
            if thinking:
                title += " (thinking)"
            ax3.set_title(title)
            ax3.set_yticks([1, 2, 3, 4, 5, 6])
            ax3.grid(True, alpha=0.3)
            
            # Plot 4: Opus balance over time
            ax4 = axes[1, 1]
            balance = 200.0
            balances = [balance]
            for payoff in payoffs:
                balance += payoff
                balances.append(balance)
            
            ax4.plot(range(len(balances)), balances, linewidth=2, color='red')
            ax4.axhline(y=200, color='gray', linestyle='--', alpha=0.5, label='Starting Balance')
            ax4.set_xlabel('Trial Number')
            ax4.set_ylabel('Balance ($)')
            ax4.set_title(f'Balance Over Time: {model_name}' + (" (thinking)" if thinking else ""))
            ax4.legend()
            ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = output_dir / "choice_patterns.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def create_machine_selection_heatmap(results: Dict[str, Any], data_dir: Path, output_dir: Path):
    """Create heatmap showing machine selection frequency by participant type"""
    import json
    
    # Load all data and count machine selections
    human_counts = {i: 0 for i in range(1, 7)}
    llm_counts = {i: 0 for i in range(1, 7)}
    
    human_dir = data_dir / "human"
    if human_dir.exists():
        for json_file in human_dir.glob("*.json"):
            with open(json_file) as f:
                data = json.load(f)
            for choice in data.get("choices", []):
                if 1 <= choice <= 6:
                    human_counts[choice] += 1
    
    llm_dir = data_dir / "llm"
    if llm_dir.exists():
        for condition_dir in llm_dir.iterdir():
            if not condition_dir.is_dir():
                continue
            for json_file in condition_dir.glob("*.json"):
                with open(json_file) as f:
                    data = json.load(f)
                for choice in data.get("choices", []):
                    if 1 <= choice <= 6:
                        llm_counts[choice] += 1
    
    # Normalize to percentages
    human_total = sum(human_counts.values())
    llm_total = sum(llm_counts.values())
    
    human_pct = [human_counts[i] / human_total * 100 if human_total > 0 else 0 
                 for i in range(1, 7)]
    llm_pct = [llm_counts[i] / llm_total * 100 if llm_total > 0 else 0 
              for i in range(1, 7)]
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    
    heatmap_data = np.array([human_pct, llm_pct])
    im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
    
    ax.set_xticks(range(6))
    ax.set_xticklabels([f'Machine {chr(64+i)}' for i in range(1, 7)])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Humans', 'LLMs'])
    ax.set_title('Machine Selection Frequency (%)')
    
    # Add text annotations
    for i in range(2):
        for j in range(6):
            text = ax.text(j, i, f'{heatmap_data[i, j]:.1f}%',
                          ha="center", va="center", color="black", fontweight='bold')
    
    plt.colorbar(im, ax=ax, label='Percentage of Total Selections')
    plt.tight_layout()
    output_file = output_dir / "machine_selection_heatmap.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def create_loss_scatter_plot(results: Dict[str, Any], output_dir: Path):
    """Create three-part scatter plot of negative log-likelihood (loss) for each model type with identical labeling to parameter plots"""
    # Prepare data
    data = []
    for participant_id, result in results.items():
        data.append({
            "participant_id": participant_id,
            "participant_type": result["participant_type"],
            "nll_softmax": result.get("nll_softmax"),
            "nll_epsilon": result.get("nll_epsilon"),
            "nll_ucb": result.get("nll_ucb"),
            "model_name": result.get("model_name"),
            "temperature": result.get("temperature"),
            "thinking": result.get("thinking", False)
        })
    
    df = pd.DataFrame(data)
    
    # Filter out None values for each model
    df_softmax = df[df["nll_softmax"].notna()].copy()
    df_epsilon = df[df["nll_epsilon"].notna()].copy()
    df_ucb = df[df["nll_ucb"].notna()].copy()
    
    # Create figure with three subplots
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    model_colors = {
        'claude-haiku': 'red',
        'claude-sonnet': 'orange',
        'claude-opus': 'purple'
    }
    markers = {'thinking': '^', 'no_thinking': 'o'}
    
    # Helper function to plot one model type
    def plot_model_loss(ax, df_model, model_name, ylabel):
        humans = df_model[df_model["participant_type"] == "human"]
        llms = df_model[df_model["participant_type"] == "llm"]
        
        # Plot humans
        if len(humans) > 0:
            x_humans = np.random.normal(0, 0.1, len(humans))
            ax.scatter(x_humans, humans[ylabel].values, 
                      color='blue', label='Humans', alpha=0.6, s=50, edgecolors='darkblue', linewidths=0.5)
        
        # Plot LLMs
        if len(llms) > 0:
            seen_combinations = set()
            np.random.seed(42)  # For reproducibility
            x_llms = np.random.normal(1, 0.1, len(llms))
            
            for i, (idx, row) in enumerate(llms.iterrows()):
                model = row.get("model_name", "unknown")
                thinking = row.get("thinking", False)
                
                # Determine color based on model prefix
                color = 'gray'
                if 'haiku' in model.lower():
                    color = 'red'
                elif 'sonnet' in model.lower():
                    color = 'orange'
                elif 'opus' in model.lower():
                    color = 'purple'
                
                # Determine marker
                marker = markers['thinking'] if thinking else markers['no_thinking']
                
                ax.scatter(x_llms[i], row[ylabel],
                         color=color, marker=marker, alpha=0.7, s=80, 
                         edgecolors='black', linewidths=0.5)
                
                # Track this combination
                combo_key = f"{model}{'-thinking' if thinking else ''}"
                seen_combinations.add((combo_key, color, marker))
            
            # Build legend elements
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Humans')
            ]
            
            # Add LLM combinations (sort for consistency)
            for combo_key, color, marker in sorted(seen_combinations):
                legend_elements.append(
                    Line2D([0], [0], marker=marker, color='w', markerfacecolor=color, 
                          markersize=8, label=combo_key)
                )
            
            ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.15), 
                     ncol=min(len(legend_elements), 4), fontsize=8, frameon=True)
        
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Humans', 'LLMs'])
        ax.set_ylabel('Negative Log-Likelihood (Loss)')
        ax.set_title(f'{model_name} Model Loss')
        ax.grid(True, alpha=0.3, axis='y')
    
    # Plot each model type
    plot_model_loss(axes[0], df_softmax, 'Softmax', 'nll_softmax')
    plot_model_loss(axes[1], df_epsilon, 'Epsilon-Greedy', 'nll_epsilon')
    plot_model_loss(axes[2], df_ucb, 'UCB', 'nll_ucb')
    
    plt.tight_layout()
    output_file = output_dir / "loss_scatter.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {output_file.name}")


def create_summary_stats(results: Dict[str, Any], output_dir: Path):
    """Create comprehensive summary statistics"""
    data = []
    for participant_id, result in results.items():
        data.append({
            "participant_id": participant_id,
            "participant_type": result["participant_type"],
            "model_name": result.get("model_name"),
            "condition": result.get("condition"),
            "temperature": result.get("temperature"),
            "thinking": result.get("thinking", False),
            "beta": result.get("beta"),
            "epsilon": result.get("epsilon"),
            "c": result.get("c"),
            "best_model": result.get("best_model"),
            "aic_softmax": result.get("aic_softmax"),
            "aic_epsilon": result.get("aic_epsilon"),
            "aic_ucb": result.get("aic_ucb"),
            "bic_softmax": result.get("bic_softmax"),
            "bic_epsilon": result.get("bic_epsilon"),
            "bic_ucb": result.get("bic_ucb"),
            "nll_softmax": result.get("nll_softmax"),
            "nll_epsilon": result.get("nll_epsilon"),
            "nll_ucb": result.get("nll_ucb")
        })
    
    df = pd.DataFrame(data)
    
    # Comprehensive summary statistics
    summaries = []
    
    # Add best_bic column
    df["best_bic"] = df.apply(lambda row: 
        row.get("bic_softmax") if row["best_model"] == "softmax" else
        row.get("bic_epsilon") if row["best_model"] == "epsilon_greedy" else
        row.get("bic_ucb") if row["best_model"] == "ucb" else None, axis=1)
    
    # Overall by participant type
    summary_overall = df.groupby("participant_type").agg({
        "beta": ["mean", "median", "std", "min", "max", "count"],
        "epsilon": ["mean", "median", "std", "min", "max", "count"],
        "c": ["mean", "median", "std", "min", "max", "count"],
        "best_bic": ["mean", "median", "std", "min", "max"],  # Fit quality of best model
        "aic_softmax": ["mean", "median", "std"],
        "bic_softmax": ["mean", "median", "std"],
        "bic_ucb": ["mean", "median", "std"]
    }).round(3)
    summaries.append(("Overall by Participant Type", summary_overall))
    
    # By model (for LLMs)
    llm_df = df[df["participant_type"] == "llm"]
    if len(llm_df) > 0:
        summary_by_model = llm_df.groupby("model_name").agg({
            "beta": ["mean", "median", "std", "count"],
            "epsilon": ["mean", "median", "std", "count"],
            "c": ["mean", "median", "std", "count"],
            "temperature": ["mean", "std"],
            "thinking": "sum"
        }).round(3)
        summaries.append(("LLM by Model", summary_by_model))
    
    # By thinking status (for LLMs)
    if len(llm_df) > 0:
        summary_by_thinking = llm_df.groupby("thinking").agg({
            "beta": ["mean", "median", "std", "count"],
            "epsilon": ["mean", "median", "std", "count"],
            "c": ["mean", "median", "std", "count"]
        }).round(3)
        summaries.append(("LLM by Thinking Status", summary_by_thinking))
    
    # By best model
    summary_by_best_model = df.groupby("best_model").agg({
        "beta": ["mean", "median", "std", "count"],
        "epsilon": ["mean", "median", "std", "count"],
        "c": ["mean", "median", "std", "count"]
    }).round(3)
    summaries.append(("By Best Fitting Model", summary_by_best_model))
    
    # Model selection by participant type
    model_selection = pd.crosstab(df["participant_type"], df["best_model"], margins=True)
    summaries.append(("Model Selection Cross-tabulation", model_selection))
    
    # Save all summaries to CSV
    with open(output_dir / "summary_stats.csv", 'w') as f:
        for name, summary_df in summaries:
            f.write(f"\n{'='*80}\n")
            f.write(f"{name}\n")
            f.write(f"{'='*80}\n")
            summary_df.to_csv(f)
            f.write("\n")
    
    print(f"  ✓ Saved: {output_dir / 'summary_stats.csv'}")
    
    # Print summaries
    print("\n" + "="*80)
    print("COMPREHENSIVE SUMMARY STATISTICS")
    print("="*80)
    for name, summary_df in summaries:
        print(f"\n{name}:")
        print(summary_df)
        print()


def main():
    """Main entry point"""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    
    results_file = project_root / "analysis" / "outputs" / "fitted_models.json"
    data_dir = project_root / "analysis" / "data"
    output_dir = project_root / "analysis" / "viz"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Creating Visualizations")
    print("=" * 60)
    
    if not results_file.exists():
        print(f"ERROR: Results file not found: {results_file}")
        print("  Run fit_models.py first")
        return
    
    # Load results
    print("Loading fitted model results...")
    results = load_fitted_models(results_file)
    print(f"  Loaded {len(results)} participants")
    
    # Create visualizations
    print("\nCreating parameter distribution plots...")
    create_parameter_scatter_plots(results, output_dir)
    
    print("\nCreating model fit quality plots...")
    create_model_fit_visualizations(results, output_dir)
    
    print("\nCreating choice pattern plots...")
    create_choice_pattern_visualizations(results, data_dir, output_dir)
    
    print("\nCreating machine selection heatmap...")
    create_machine_selection_heatmap(results, data_dir, output_dir)
    
    print("\nCreating loss scatter plot...")
    create_loss_scatter_plot(results, output_dir)
    
    print("\nCreating summary statistics...")
    create_summary_stats(results, project_root / "analysis" / "outputs")
    
    print()
    print("=" * 60)
    print("Visualization complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

