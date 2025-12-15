# Bandit Model Fitting Analysis

This directory contains scripts for analyzing bandit task data from both human and LLM participants.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure Supabase credentials are in `../human-trials/.env`:
   - `VITE_PUBLIC_SUPABASE_URL`
   - `VITE_PUBLIC_SUPABASE_ANON_KEY`

## Usage

### Step 1: Load Data

Load LLM data:
```bash
python scripts/load_llm_data.py
```

Load human data from Supabase:
```bash
python scripts/load_human_data.py
```

### Step 2: Fit Models

Fit softmax and epsilon-greedy models to all participants:
```bash
python scripts/fit_models.py
```

This will:
- Compute value estimates for each participant
- Fit softmax (beta) and epsilon-greedy (epsilon) parameters
- Compare models using AIC/BIC
- Save results to `outputs/fitted_models.json`

### Step 3: Create Visualizations

Generate visualizations:
```bash
python scripts/create_visualizations.py
```

This creates:
- `viz/parameter_distributions.png` - Scatter plots of beta and epsilon parameters
- `viz/model_fit_quality.png` - Model fit quality metrics
- `outputs/summary_stats.csv` - Summary statistics table

## Directory Structure

```
analysis/
├── data/
│   ├── llm/          # LLM trial data (copied from llm-trials/data/)
│   └── human/         # Human trial data (fetched from Supabase)
├── scripts/
│   ├── load_llm_data.py
│   ├── load_human_data.py
│   ├── fit_models.py
│   └── create_visualizations.py
├── outputs/
│   ├── fitted_models.json
│   └── summary_stats.csv
└── viz/
    ├── parameter_distributions.png
    └── model_fit_quality.png
```

## Model Fitting Details

### Softmax Model
- Parameter: `beta` (temperature)
- Higher beta = more random exploration
- Typical range: 1-10 for humans

### Epsilon-Greedy Model
- Parameter: `epsilon` (exploration probability)
- Higher epsilon = more random choices
- Typical range: 0.05-0.3 for humans

### Model Comparison
- Uses BIC (Bayesian Information Criterion) to select best model
- Lower BIC = better fit (accounts for model complexity)

