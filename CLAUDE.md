# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Titanic survival prediction data science project with a multi-agent pipeline that takes raw CSV data through cleaning, EDA, ML modeling, and final report generation.

## Environment

- Python 3.12 via pyenv (`python3`)
- Jupyter available via pyenv (`jupyter`)
- Core libraries: pandas, numpy, scikit-learn, matplotlib, seaborn

Run a script: `python3 <script.py>`
Launch Jupyter: `jupyter notebook`

## Directory Structure

```
00_data/raw/         # Raw input: titanic_raw.csv (891 rows, 12 columns)
01_data_processed/   # Output of data-engineer agent
02_eda/              # Output of data-analyst-eda agent (visuals, reports)
03_models/           # Output of ml-model-scientist agent
04_final/            # Output of technical-writer-qa agent
```
The `01_`–`04_` directories are created by the agents as the pipeline runs.

## Multi-Agent Pipeline

Five specialized subagents live in `.claude/agents/` and execute in sequence:

| Agent | Role | Trigger |
|---|---|---|
| `project-orchestrator` | Decomposes goals, sequences the other agents, tracks outputs | Start here for end-to-end runs |
| `data-engineer` | Cleans/validates raw data, imputes missing values, engineers features | Raw CSV → cleaned dataset |
| `data-analyst-eda` | Descriptive stats, correlation analysis, visualizations | Cleaned data → EDA report |
| `ml-model-scientist` | Trains models, tunes hyperparameters, SHAP feature importance | Cleaned data + EDA insights → model artifacts |
| `technical-writer-qa` | Assembles `final_report.md` and `executable_analysis.ipynb` | All prior outputs → deliverables |

**To run the full pipeline**, use the `project-orchestrator` agent — it will call the others in order.  
**To run a single phase**, invoke the relevant agent directly with the appropriate input path.

## Dataset

`00_data/raw/titanic_raw.csv` — standard Titanic dataset:
- Target: `Survived` (0/1)
- Raw features: `Pclass`, `Sex`, `Age` (has nulls), `SibSp`, `Parch`, `Fare`, `Cabin` (sparse), `Embarked`, `Name`, `Ticket`
- Engineered features (output of data-engineer): `Title` (from Name), `FamilySize`, `FamilyGroup`, `IsChild`, `FarePerPerson`
- Age is imputed per-Title-group median (not global median) to preserve child/adult distinction

## Final Deliverables

The `technical-writer-qa` agent produces two canonical outputs:
- `04_final/final_report.md` — executive summary through technical appendix
- `04_final/executable_analysis.ipynb` — consolidated, runnable notebook of the full pipeline
