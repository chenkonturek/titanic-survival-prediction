# Titanic Survival Prediction

Binary classification pipeline predicting passenger survival on the Titanic using a multi-agent data science workflow.

**Best model:** XGBoost — 77.6% accuracy, AUC-ROC 0.80 on held-out test set.

## Quick Start

```bash
# Run the full pipeline (data cleaning → EDA → modeling → report)
# Invoke the project-orchestrator agent in Claude Code
```

Or run the end-to-end notebook:

```bash
jupyter notebook 04_final/executable_analysis.ipynb
```

## Pipeline

Five agents execute in sequence:

| Stage | Agent | Output |
|---|---|---|
| Data cleaning | `data-engineer` | `01_data_processed/` |
| Exploratory analysis | `data-analyst-eda` | `02_eda/` |
| Modeling & SHAP | `ml-model-scientist` | `03_models/` |
| Report & notebook | `technical-writer-qa` | `04_final/` |

## Top 5 Features (SHAP)

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | Sex | 1.192 |
| 2 | Pclass | 0.529 |
| 3 | Fare | 0.396 |
| 4 | Age | 0.245 |
| 5 | Embarked | 0.199 |

## Results

| Metric | Value |
|---|---|
| Accuracy | 77.6% |
| AUC-ROC | 0.802 |
| F1 (survived) | 0.674 |

Data split: 70% train / 15% validation / 15% test, stratified, `random_state=42`.

## Directory Structure

```
00_data/raw/            # Raw input: titanic_raw.csv (891 rows, 12 columns)
01_data_processed/      # Cleaned dataset + transformation report
02_eda/                 # Visualizations (PNG) + EDA report
03_models/              # best_model.pkl, SHAP plot, metrics
04_final/               # final_report.md, executable_analysis.ipynb
.claude/agents/         # Agent definitions
```

## Requirements

- Python 3.12
- pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost, shap
