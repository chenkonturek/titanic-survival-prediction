# Plan: Titanic Survival Prediction — Multi-Agent Pipeline

## Context

The user wants to run the full Titanic data science pipeline using the existing multi-agent system. The goal is binary classification (Survived 0/1), using proper train/validation/test splits for model verification, and producing an analysis report that explains the top 5 most important features. No code or output directories exist yet — this is a clean first run.

---

## Approach: Invoke `project-orchestrator` with scoped instructions

Trigger the `project-orchestrator` agent with a detailed prompt that propagates the specific requirements (train/val/test split, top-5 feature importance, SHAP values) down to each sub-agent. The orchestrator will call the four downstream agents in sequence.

---

## Step-by-Step Execution Plan

### Step 1 — Launch `project-orchestrator`

Invoke the agent directly via the Claude Code sub-agent system with the following goal statement:

> **Goal:** Analyze the Titanic dataset at `00_data/raw/titanic_raw.csv` and predict passenger survival (binary classification on `Survived`).
>
> **Requirements passed to each sub-agent:**
> - **data-engineer:** Clean the raw CSV (impute `Age` with median, drop or flag sparse `Cabin`, handle 2 missing `Embarked` rows). Encode `Sex` and `Embarked` as numerics. Engineer `FamilySize = SibSp + Parch + 1` and `IsAlone` binary. Drop `Name`, `Ticket`, `PassengerId`. Save cleaned data and a transformation summary to `01_data_processed/`.
> - **data-analyst-eda:** Produce descriptive stats, survival rate breakdowns by `Pclass`, `Sex`, `Age` bucket, and `FamilySize`. Generate correlation heatmap and distribution plots. Save report and PNG visualizations to `02_eda/`.
> - **ml-model-scientist:** Split data **70% train / 15% validation / 15% test** (stratified by `Survived`, random_state=42). Train at minimum a Random Forest and a Gradient Boosted tree (XGBoost or sklearn GBM). Tune via grid/random search on the validation set. Evaluate final model on the held-out test set (accuracy, AUC-ROC, F1, confusion matrix). Compute and visualize **SHAP values** to identify and rank the **top 5 most important features**. Save all artifacts and reports to `03_models/`.
> - **technical-writer-qa:** Consolidate all outputs into `04_final/final_report.md` (executive summary → methodology → key findings → top-5 feature importance explanation → recommendations → technical appendix) and `04_final/executable_analysis.ipynb` (end-to-end runnable notebook).

---

## Agent Sequence

```
project-orchestrator
  └─► data-engineer          → 01_data_processed/titanic_clean.csv + summary
  └─► data-analyst-eda       → 02_eda/eda_report.md + PNG visualizations
  └─► ml-model-scientist     → 03_models/ (model files, metrics, SHAP plots)
  └─► technical-writer-qa    → 04_final/final_report.md + executable_analysis.ipynb
```

---

## Critical Files

| File | Role |
|---|---|
| `00_data/raw/titanic_raw.csv` | Raw input (891 rows, 12 cols) |
| `.claude/agents/project-orchestrator.md` | Orchestrator agent definition |
| `.claude/agents/data-engineer.md` | Cleaning/feature engineering agent |
| `.claude/agents/data-analyst-eda.md` | EDA agent |
| `.claude/agents/ml-model-scientist.md` | Modeling/SHAP agent |
| `.claude/agents/technical-writer-qa.md` | Report/notebook agent |
| `CLAUDE.md` | Project-level instructions (Python 3.12, pyenv) |

---

## Key Constraints

- Python 3.12 via pyenv (`python3` command)
- Libraries available: pandas, numpy, scikit-learn, matplotlib, seaborn
- XGBoost may need `pip install xgboost` if not present; SHAP needs `pip install shap`
- Output dirs (`01_`–`04_`) are created by agents on first write

---

## Verification

After the pipeline completes, confirm:
1. `01_data_processed/titanic_clean.csv` exists and has no nulls in key feature columns
2. `02_eda/` contains at least one PNG and a markdown EDA report
3. `03_models/` contains model artifacts and a SHAP feature importance plot/table with top 5 features ranked
4. `04_final/final_report.md` references the top 5 features with explanation
5. `04_final/executable_analysis.ipynb` runs end-to-end without errors (`jupyter nbconvert --to notebook --execute`)
