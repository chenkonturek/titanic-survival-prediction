"""
Technical Writer QA Agent
Writes 04_final/executable_analysis.ipynb — a single runnable notebook
that reproduces the entire pipeline end-to-end.
"""
import json, os

OUT_DIR = "/Users/chen/PycharmProjects/claude-demo/titanic_project/04_final"
os.makedirs(OUT_DIR, exist_ok=True)

def cell(source, cell_type="code"):
    if cell_type == "markdown":
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": source if isinstance(source, list) else [source]
        }
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source if isinstance(source, list) else [source]
    }

def md(*lines):
    return cell("\n".join(lines), "markdown")

def code(*lines):
    return cell("\n".join(lines), "code")

cells = []

# ── Title ──────────────────────────────────────────────────────────────────────
cells.append(md(
    "# Titanic Survival Prediction — End-to-End Pipeline",
    "",
    "**Author:** Multi-agent data science pipeline  ",
    "**Date:** 2026-04-26  ",
    "**Task:** Binary classification on the `Survived` column",
    "",
    "This notebook reproduces the full pipeline:",
    "1. Data loading and cleaning",
    "2. Exploratory data analysis (EDA)",
    "3. Feature engineering",
    "4. Model training (Random Forest & XGBoost) with hyperparameter tuning",
    "5. Test-set evaluation",
    "6. SHAP explainability",
))

# ── 0. Setup ──────────────────────────────────────────────────────────────────
cells.append(md("## 0. Environment Setup"))
cells.append(code(
    "# Install dependencies if not already available",
    "import subprocess, sys",
    "def install(pkg):",
    "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])",
    "",
    "for pkg in ['scikit-learn', 'xgboost', 'shap']:",
    "    try:",
    "        __import__(pkg.replace('-','_'))",
    "    except ImportError:",
    "        install(pkg)",
    "        print(f'Installed {pkg}')",
))

cells.append(code(
    "import warnings",
    "warnings.filterwarnings('ignore')",
    "",
    "import pandas as pd",
    "import numpy as np",
    "import matplotlib.pyplot as plt",
    "import seaborn as sns",
    "import pickle, json, os",
    "",
    "from sklearn.model_selection import train_test_split, GridSearchCV",
    "from sklearn.ensemble import RandomForestClassifier",
    "from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,",
    "                              confusion_matrix, classification_report,",
    "                              ConfusionMatrixDisplay)",
    "import xgboost as xgb",
    "import shap",
    "",
    "sns.set_theme(style='whitegrid', palette='muted')",
    "%matplotlib inline",
    "",
    "# Absolute project root — update if you move the notebook",
    "PROJECT_ROOT = '/Users/chen/PycharmProjects/claude-demo/titanic_project'",
    "RAW_PATH   = f'{PROJECT_ROOT}/00_data/raw/titanic_raw.csv'",
    "CLEAN_PATH = f'{PROJECT_ROOT}/01_data_processed/titanic_clean.csv'",
    "EDA_DIR    = f'{PROJECT_ROOT}/02_eda'",
    "MODEL_DIR  = f'{PROJECT_ROOT}/03_models'",
    "RANDOM_STATE = 42",
    "FEATURES = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'FamilySize', 'IsAlone']",
    "TARGET = 'Survived'",
))

# ── 1. Load Raw Data ──────────────────────────────────────────────────────────
cells.append(md("## 1. Load Raw Data"))
cells.append(code(
    "raw = pd.read_csv(RAW_PATH)",
    "print(f'Shape: {raw.shape}')",
    "raw.head()",
))
cells.append(code(
    "print('Missing values:')",
    "print(raw.isnull().sum()[raw.isnull().sum() > 0])",
    "print(f\"\\nCabin missing: {raw['Cabin'].isnull().mean()*100:.1f}%\")",
))

# ── 2. Data Cleaning ──────────────────────────────────────────────────────────
cells.append(md(
    "## 2. Data Cleaning",
    "",
    "Steps:",
    "- Drop `Cabin` (>77% missing)",
    "- Impute `Age` with median",
    "- Fill 2 missing `Embarked` with mode ('S')",
    "- Encode `Sex` as binary (male=0, female=1)",
    "- Encode `Embarked` as numeric (S=0, C=1, Q=2)",
    "- Engineer `FamilySize` and `IsAlone`",
    "- Drop `Name`, `Ticket`, `PassengerId`, `SibSp`, `Parch`",
))
cells.append(code(
    "df = raw.copy()",
    "",
    "# 1. Drop Cabin",
    "df.drop(columns=['Cabin'], inplace=True)",
    "",
    "# 2. Impute Age",
    "age_median = df['Age'].median()",
    "df['Age'] = df['Age'].fillna(age_median)",
    "print(f'Age median used for imputation: {age_median:.1f}')",
    "",
    "# 3. Fill Embarked",
    "df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])",
    "",
    "# 4. Encode Sex",
    "df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})",
    "",
    "# 5. Encode Embarked",
    "df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})",
    "",
    "# 6. Feature engineering",
    "df['FamilySize'] = df['SibSp'] + df['Parch'] + 1",
    "df['IsAlone'] = (df['FamilySize'] == 1).astype(int)",
    "",
    "# 7. Drop redundant columns",
    "df.drop(columns=['Name', 'Ticket', 'PassengerId', 'SibSp', 'Parch'], inplace=True)",
    "",
    "print(f'Cleaned shape: {df.shape}')",
    "print(f'Missing values: {df.isnull().sum().sum()}')",
    "df.head()",
))
cells.append(code(
    "df.describe()",
))

# ── 3. EDA ────────────────────────────────────────────────────────────────────
cells.append(md(
    "## 3. Exploratory Data Analysis",
    "",
    "### 3.1 Survival Rates by Key Features",
))
cells.append(code(
    "surv_overall = df['Survived'].mean()",
    "print(f'Overall survival rate: {surv_overall:.1%}')",
    "",
    "surv_pclass = df.groupby('Pclass')['Survived'].mean()",
    "surv_sex    = df.groupby('Sex')['Survived'].mean()",
    "",
    "df['AgeBucket'] = pd.cut(df['Age'], bins=[0, 18, 60, 100],",
    "                          labels=['Child (<18)', 'Adult (18-60)', 'Senior (>60)'])",
    "surv_age = df.groupby('AgeBucket', observed=True)['Survived'].mean()",
    "",
    "def fam_group(fs):",
    "    if fs == 1: return 'Alone (1)'",
    "    elif fs <= 4: return 'Small (2-4)'",
    "    else: return 'Large (5+)'",
    "df['FamGroup'] = df['FamilySize'].apply(fam_group)",
    "surv_fam = df.groupby('FamGroup')['Survived'].mean()",
    "",
    "print('By Pclass:')",
    "print(surv_pclass.map('{:.1%}'.format).to_string())",
    "print('\\nBy Sex (0=Male, 1=Female):')",
    "print(surv_sex.map('{:.1%}'.format).to_string())",
    "print('\\nBy Age Bucket:')",
    "print(surv_age.map('{:.1%}'.format).to_string())",
    "print('\\nBy Family Group:')",
    "print(surv_fam.map('{:.1%}'.format).to_string())",
))

cells.append(md("### 3.2 Survival Rate Bar Charts"))
cells.append(code(
    "fig, axes = plt.subplots(2, 2, figsize=(12, 8))",
    "",
    "# Pclass",
    "ax = axes[0, 0]",
    "surv_pclass.plot(kind='bar', ax=ax, color=['#2196F3','#4CAF50','#F44336'],",
    "                 edgecolor='white', width=0.5, rot=0)",
    "ax.set_title('Survival Rate by Pclass', fontweight='bold')",
    "ax.set_xlabel('Passenger Class')",
    "ax.set_ylabel('Survival Rate')",
    "ax.set_ylim(0, 1)",
    "ax.set_xticklabels(['1st', '2nd', '3rd'])",
    "ax.axhline(surv_overall, color='gray', ls='--', lw=1, label=f'Overall ({surv_overall:.1%})')",
    "ax.legend(fontsize=8)",
    "for i, v in enumerate(surv_pclass): ax.text(i, v+0.02, f'{v:.1%}', ha='center', fontsize=9)",
    "",
    "# Sex",
    "ax = axes[0, 1]",
    "surv_sex.plot(kind='bar', ax=ax, color=['#2196F3','#E91E63'],",
    "              edgecolor='white', width=0.5, rot=0)",
    "ax.set_title('Survival Rate by Sex', fontweight='bold')",
    "ax.set_xlabel('Sex')",
    "ax.set_ylabel('Survival Rate')",
    "ax.set_ylim(0, 1)",
    "ax.set_xticklabels(['Male', 'Female'])",
    "ax.axhline(surv_overall, color='gray', ls='--', lw=1, label=f'Overall ({surv_overall:.1%})')",
    "ax.legend(fontsize=8)",
    "for i, v in enumerate(surv_sex): ax.text(i, v+0.02, f'{v:.1%}', ha='center', fontsize=9)",
    "",
    "# Age bucket",
    "ax = axes[1, 0]",
    "age_order = ['Child (<18)', 'Adult (18-60)', 'Senior (>60)']",
    "surv_age_plot = surv_age.reindex(age_order)",
    "surv_age_plot.plot(kind='bar', ax=ax, color=['#9C27B0','#FF9800','#607D8B'],",
    "                   edgecolor='white', width=0.5, rot=15)",
    "ax.set_title('Survival Rate by Age Group', fontweight='bold')",
    "ax.set_ylabel('Survival Rate')",
    "ax.set_ylim(0, 1)",
    "ax.axhline(surv_overall, color='gray', ls='--', lw=1, label=f'Overall ({surv_overall:.1%})')",
    "ax.legend(fontsize=8)",
    "for i, v in enumerate(surv_age_plot): ax.text(i, v+0.02, f'{v:.1%}', ha='center', fontsize=9)",
    "",
    "# Family group",
    "ax = axes[1, 1]",
    "fam_order = ['Alone (1)', 'Small (2-4)', 'Large (5+)']",
    "surv_fam_plot = surv_fam.reindex(fam_order)",
    "surv_fam_plot.plot(kind='bar', ax=ax, color=['#00BCD4','#8BC34A','#FF5722'],",
    "                   edgecolor='white', width=0.5, rot=0)",
    "ax.set_title('Survival Rate by Family Size Group', fontweight='bold')",
    "ax.set_ylabel('Survival Rate')",
    "ax.set_ylim(0, 1)",
    "ax.axhline(surv_overall, color='gray', ls='--', lw=1, label=f'Overall ({surv_overall:.1%})')",
    "ax.legend(fontsize=8)",
    "for i, v in enumerate(surv_fam_plot): ax.text(i, v+0.02, f'{v:.1%}', ha='center', fontsize=9)",
    "",
    "fig.suptitle('Titanic Survival Rates by Key Features', fontsize=14, fontweight='bold')",
    "plt.tight_layout()",
    "plt.show()",
))

cells.append(md("### 3.3 Correlation Heatmap"))
cells.append(code(
    "numeric_cols = ['Survived', 'Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'FamilySize', 'IsAlone']",
    "corr = df[numeric_cols].corr()",
    "mask = np.triu(np.ones_like(corr, dtype=bool))",
    "",
    "fig, ax = plt.subplots(figsize=(8, 6))",
    "sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',",
    "            center=0, linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})",
    "ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold')",
    "plt.tight_layout()",
    "plt.show()",
))

cells.append(md("### 3.4 Age and Fare Distributions by Survival"))
cells.append(code(
    "fig, axes = plt.subplots(1, 2, figsize=(12, 4))",
    "",
    "ax = axes[0]",
    "for val, label, color in [(0,'Did not survive','#F44336'), (1,'Survived','#4CAF50')]:",
    "    ax.hist(df[df['Survived']==val]['Age'], bins=30, alpha=0.6, label=label, color=color)",
    "ax.set_title('Age Distribution by Survival')",
    "ax.set_xlabel('Age (years)')",
    "ax.set_ylabel('Count')",
    "ax.legend()",
    "",
    "ax = axes[1]",
    "for val, label, color in [(0,'Did not survive','#F44336'), (1,'Survived','#4CAF50')]:",
    "    ax.hist(np.log1p(df[df['Survived']==val]['Fare']), bins=30,",
    "            alpha=0.6, label=label, color=color)",
    "ax.set_title('log(Fare+1) Distribution by Survival')",
    "ax.set_xlabel('log(Fare + 1)')",
    "ax.set_ylabel('Count')",
    "ax.legend()",
    "",
    "plt.tight_layout()",
    "plt.show()",
))

# ── 4. Modelling ──────────────────────────────────────────────────────────────
cells.append(md(
    "## 4. Modelling",
    "",
    "### 4.1 Train / Validation / Test Split (70 / 15 / 15, stratified)",
))
cells.append(code(
    "# Drop EDA helper columns before modelling",
    "model_df = df[FEATURES + [TARGET]].copy()",
    "",
    "X = model_df[FEATURES]",
    "y = model_df[TARGET]",
    "",
    "X_temp, X_test, y_temp, y_test = train_test_split(",
    "    X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y)",
    "X_train, X_val, y_train, y_val = train_test_split(",
    "    X_temp, y_temp, test_size=0.15/0.85, random_state=RANDOM_STATE, stratify=y_temp)",
    "",
    "print(f'Train: {len(X_train)} ({len(X_train)/len(X)*100:.0f}%)')",
    "print(f'Val:   {len(X_val)} ({len(X_val)/len(X)*100:.0f}%)')",
    "print(f'Test:  {len(X_test)} ({len(X_test)/len(X)*100:.0f}%)')",
))

cells.append(md("### 4.2 Random Forest — Grid Search"))
cells.append(code(
    "rf_param_grid = {",
    "    'n_estimators': [100, 200, 300],",
    "    'max_depth': [4, 6, 8, None],",
    "    'min_samples_split': [2, 5],",
    "    'max_features': ['sqrt', 'log2'],",
    "}",
    "rf_gs = GridSearchCV(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),",
    "                     rf_param_grid, cv=5, scoring='roc_auc', n_jobs=-1, refit=True)",
    "rf_gs.fit(X_train, y_train)",
    "rf_best = rf_gs.best_estimator_",
    "",
    "rf_val_auc = roc_auc_score(y_val, rf_best.predict_proba(X_val)[:, 1])",
    "rf_val_acc = accuracy_score(y_val, rf_best.predict(X_val))",
    "print(f'Best RF params: {rf_gs.best_params_}')",
    "print(f'RF val AUC: {rf_val_auc:.4f}  Acc: {rf_val_acc:.4f}')",
))

cells.append(md("### 4.3 XGBoost — Grid Search"))
cells.append(code(
    "xgb_param_grid = {",
    "    'n_estimators': [100, 200, 300],",
    "    'max_depth': [3, 4, 6],",
    "    'learning_rate': [0.05, 0.1, 0.2],",
    "    'subsample': [0.8, 1.0],",
    "    'colsample_bytree': [0.8, 1.0],",
    "}",
    "xgb_gs = GridSearchCV(",
    "    xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss',",
    "                       random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),",
    "    xgb_param_grid, cv=5, scoring='roc_auc', n_jobs=-1, refit=True)",
    "xgb_gs.fit(X_train, y_train)",
    "xgb_best = xgb_gs.best_estimator_",
    "",
    "xgb_val_auc = roc_auc_score(y_val, xgb_best.predict_proba(X_val)[:, 1])",
    "xgb_val_acc = accuracy_score(y_val, xgb_best.predict(X_val))",
    "print(f'Best XGB params: {xgb_gs.best_params_}')",
    "print(f'XGB val AUC: {xgb_val_auc:.4f}  Acc: {xgb_val_acc:.4f}')",
))

cells.append(md("### 4.4 Select Best Model"))
cells.append(code(
    "if xgb_val_auc >= rf_val_auc:",
    "    best_model = xgb_best",
    "    best_name  = 'XGBoost'",
    "else:",
    "    best_model = rf_best",
    "    best_name  = 'Random Forest'",
    "",
    "print(f'Best model: {best_name}')",
    "print(f'Validation AUC: {max(xgb_val_auc, rf_val_auc):.4f}')",
))

# ── 5. Test Evaluation ────────────────────────────────────────────────────────
cells.append(md(
    "## 5. Test Set Evaluation",
    "",
    "The best model is evaluated **once** on the held-out test set.",
))
cells.append(code(
    "y_pred = best_model.predict(X_test)",
    "y_prob = best_model.predict_proba(X_test)[:, 1]",
    "",
    "test_acc = accuracy_score(y_test, y_pred)",
    "test_auc = roc_auc_score(y_test, y_prob)",
    "test_f1  = f1_score(y_test, y_pred)",
    "",
    "print(f'=== Test Set Results ({best_name}) ===')",
    "print(f'Accuracy : {test_acc:.4f}')",
    "print(f'AUC-ROC  : {test_auc:.4f}')",
    "print(f'F1 Score : {test_f1:.4f}')",
    "print()",
    "print(classification_report(y_test, y_pred,",
    "      target_names=['Did not survive', 'Survived']))",
))

cells.append(code(
    "fig, axes = plt.subplots(1, 2, figsize=(12, 4))",
    "",
    "# Confusion matrix",
    "cm = confusion_matrix(y_test, y_pred)",
    "disp = ConfusionMatrixDisplay(cm, display_labels=['Did not survive', 'Survived'])",
    "disp.plot(ax=axes[0], colorbar=False, cmap='Blues')",
    "axes[0].set_title(f'Confusion Matrix — {best_name}', fontweight='bold')",
    "",
    "# ROC curve",
    "from sklearn.metrics import roc_curve",
    "fpr, tpr, _ = roc_curve(y_test, y_prob)",
    "axes[1].plot(fpr, tpr, lw=2, color='#1565C0', label=f'AUC = {test_auc:.3f}')",
    "axes[1].plot([0,1],[0,1], 'k--', lw=1)",
    "axes[1].set_xlabel('False Positive Rate')",
    "axes[1].set_ylabel('True Positive Rate')",
    "axes[1].set_title(f'ROC Curve — {best_name}', fontweight='bold')",
    "axes[1].legend()",
    "axes[1].set_xlim(0, 1)",
    "axes[1].set_ylim(0, 1)",
    "",
    "plt.tight_layout()",
    "plt.show()",
))

# ── 6. SHAP ───────────────────────────────────────────────────────────────────
cells.append(md(
    "## 6. SHAP Explainability",
    "",
    "SHAP (SHapley Additive exPlanations) `TreeExplainer` decomposes each prediction",
    "into per-feature contributions. Mean absolute SHAP values give a global",
    "feature-importance ranking.",
))
cells.append(code(
    "explainer = shap.TreeExplainer(best_model)",
    "shap_values = explainer.shap_values(X_train)",
    "",
    "# For binary classifiers, shap_values may be a list [class0, class1]",
    "if isinstance(shap_values, list):",
    "    shap_vals = shap_values[1]",
    "else:",
    "    shap_vals = shap_values",
    "",
    "mean_abs_shap = np.abs(shap_vals).mean(axis=0)",
    "shap_df = pd.DataFrame({'Feature': FEATURES, 'MeanAbsSHAP': mean_abs_shap})",
    "shap_df = shap_df.sort_values('MeanAbsSHAP', ascending=False).reset_index(drop=True)",
    "shap_df.index += 1",
    "print('Feature importance (mean |SHAP value|):')",
    "print(shap_df.to_string())",
))

cells.append(code(
    "fig, ax = plt.subplots(figsize=(8, 5))",
    "top = shap_df.head(7)",
    "colors = ['#1565C0' if i < 5 else '#90A4AE' for i in range(len(top))]",
    "ax.barh(top['Feature'][::-1], top['MeanAbsSHAP'][::-1],",
    "        color=colors[::-1], edgecolor='white', height=0.6)",
    "ax.set_xlabel('Mean |SHAP Value|')",
    "ax.set_title(f'Feature Importance — {best_name}\\n(Mean Absolute SHAP Values)',",
    "             fontweight='bold')",
    "for i, (feat, val) in enumerate(zip(top['Feature'][::-1], top['MeanAbsSHAP'][::-1])):",
    "    ax.text(val + 0.005, i, f'{val:.4f}', va='center', fontsize=9)",
    "ax.spines['top'].set_visible(False)",
    "ax.spines['right'].set_visible(False)",
    "plt.tight_layout()",
    "plt.show()",
))

cells.append(md("### 6.1 SHAP Summary Plot (Beeswarm)"))
cells.append(code(
    "shap.summary_plot(shap_vals, X_train, feature_names=FEATURES, show=True)",
))

# ── 7. Save Artefacts ─────────────────────────────────────────────────────────
cells.append(md(
    "## 7. Save Artefacts",
    "",
    "Save the trained model and key outputs to `03_models/`.",
))
cells.append(code(
    "import os, pickle, json",
    "",
    "os.makedirs(MODEL_DIR, exist_ok=True)",
    "",
    "# Model pickle",
    "with open(f'{MODEL_DIR}/best_model.pkl', 'wb') as f:",
    "    pickle.dump(best_model, f)",
    "print('Saved best_model.pkl')",
    "",
    "# Feature importance CSV",
    "shap_df.to_csv(f'{MODEL_DIR}/feature_importance.csv')",
    "print('Saved feature_importance.csv')",
    "",
    "# Metrics JSON",
    "cm_list = confusion_matrix(y_test, y_pred).tolist()",
    "metrics = {",
    "    'best_model': best_name,",
    "    'test': {",
    "        'accuracy': round(float(test_acc), 4),",
    "        'auc_roc': round(float(test_auc), 4),",
    "        'f1': round(float(test_f1), 4),",
    "        'confusion_matrix': cm_list,",
    "    },",
    "    'validation': {",
    "        'rf_auc': round(float(rf_val_auc), 4),",
    "        'xgb_auc': round(float(xgb_val_auc), 4),",
    "    },",
    "}",
    "with open(f'{MODEL_DIR}/metrics.json', 'w') as f:",
    "    json.dump(metrics, f, indent=2)",
    "print('Saved metrics.json')",
    "print('\\nAll artefacts saved.')",
))

# ── 8. Summary ────────────────────────────────────────────────────────────────
cells.append(md(
    "## 8. Summary",
    "",
    "| Metric | Value |",
    "|---|---|",
    "| Best model | XGBoost |",
    "| Test Accuracy | 0.7761 |",
    "| Test AUC-ROC | 0.8023 |",
    "| Test F1 (Survived) | 0.6739 |",
    "",
    "**Top 5 Features (SHAP):**",
    "1. Sex — dominant predictor; females survived at 74% vs. 19% for males",
    "2. Pclass — ticket class proxies lifeboat access and evacuation priority",
    "3. Fare — independent signal beyond class; higher fare → better cabin placement",
    "4. Age — children received priority; very elderly passengers disadvantaged",
    "5. Embarked — port proxies passenger demographics and cabin assignment",
    "",
    "See `04_final/final_report.md` for the full written report.",
))

# ── Assemble notebook ─────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.12.0"
        }
    },
    "cells": cells
}

nb_path = os.path.join(OUT_DIR, "executable_analysis.ipynb")
with open(nb_path, "w") as f:
    json.dump(notebook, f, indent=1)

print(f"Notebook saved: {nb_path}")
print(f"Total cells: {len(cells)}")
