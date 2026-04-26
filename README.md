# Titanic Survival Prediction

Binary classification pipeline predicting passenger survival on the Titanic using a multi-agent data science workflow.

**Best model:** Random Forest — 79.9% accuracy, AUC-ROC 0.82 on held-out test set.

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
| 1 | Title | 0.122 |
| 2 | Sex | 0.110 |
| 3 | Pclass | 0.062 |
| 4 | FarePerPerson | 0.050 |
| 5 | Fare | 0.030 |

## Results

| Metric | Value |
|---|---|
| Accuracy | 79.9% |
| AUC-ROC | 0.821 |
| F1 (survived) | 0.733 |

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
