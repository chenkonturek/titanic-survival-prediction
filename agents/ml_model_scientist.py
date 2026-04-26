"""
ML Model Scientist Agent
Trains Random Forest and XGBoost on titanic_clean.csv, tunes on validation,
evaluates on held-out test set, computes SHAP values, and saves all artefacts.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             confusion_matrix, classification_report)
import xgboost as xgb
import shap

CLEAN_PATH = "/Users/chen/PycharmProjects/claude-demo/titanic_project/01_data_processed/titanic_clean.csv"
EDA_REPORT = "/Users/chen/PycharmProjects/claude-demo/titanic_project/02_eda/eda_report.md"
OUT_DIR = "/Users/chen/PycharmProjects/claude-demo/titanic_project/03_models"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
FEATURES = [
    "Pclass", "Sex", "Age", "Fare", "FarePerPerson",
    "Embarked", "FamilySize", "FamilyGroup", "IsChild", "Title"
]
TARGET = "Survived"

# ──────────────────────────────────────────────────────────────────────────────
# 1. Load data and EDA insights
# ──────────────────────────────────────────────────────────────────────────────
df = pd.read_csv(CLEAN_PATH)
print(f"Loaded: {df.shape}")

X = df[FEATURES]
y = df[TARGET]

# ──────────────────────────────────────────────────────────────────────────────
# 2. Split: 70% train | 15% validation | 15% test (stratified)
# ──────────────────────────────────────────────────────────────────────────────
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.15/0.85, random_state=RANDOM_STATE, stratify=y_temp)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
print(f"Train survival rate: {y_train.mean():.3f}")
print(f"Val survival rate:   {y_val.mean():.3f}")
print(f"Test survival rate:  {y_test.mean():.3f}")

# ──────────────────────────────────────────────────────────────────────────────
# 3. Model A: Random Forest — grid search on validation set
# ──────────────────────────────────────────────────────────────────────────────
print("\n--- Random Forest ---")
rf_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [4, 6, 8, None],
    "min_samples_split": [2, 5],
    "max_features": ["sqrt", "log2"],
}
rf_base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
rf_gs = GridSearchCV(rf_base, rf_param_grid, cv=5, scoring="roc_auc",
                     n_jobs=-1, refit=True)
rf_gs.fit(X_train, y_train)
rf_best = rf_gs.best_estimator_
print(f"Best RF params: {rf_gs.best_params_}")

rf_val_auc = roc_auc_score(y_val, rf_best.predict_proba(X_val)[:, 1])
rf_val_acc = accuracy_score(y_val, rf_best.predict(X_val))
print(f"RF validation — AUC: {rf_val_auc:.4f}  Acc: {rf_val_acc:.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# 4. Model B: XGBoost — grid search on validation set
# ──────────────────────────────────────────────────────────────────────────────
print("\n--- XGBoost ---")
xgb_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 4, 6],
    "learning_rate": [0.05, 0.1, 0.2],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}
xgb_base = xgb.XGBClassifier(
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=0
)
xgb_gs = GridSearchCV(xgb_base, xgb_param_grid, cv=5, scoring="roc_auc",
                      n_jobs=-1, refit=True)
xgb_gs.fit(X_train, y_train)
xgb_best = xgb_gs.best_estimator_
print(f"Best XGB params: {xgb_gs.best_params_}")

xgb_val_auc = roc_auc_score(y_val, xgb_best.predict_proba(X_val)[:, 1])
xgb_val_acc = accuracy_score(y_val, xgb_best.predict(X_val))
print(f"XGB validation — AUC: {xgb_val_auc:.4f}  Acc: {xgb_val_acc:.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# 5. Select best model (by validation AUC)
# ──────────────────────────────────────────────────────────────────────────────
if xgb_val_auc >= rf_val_auc:
    best_model = xgb_best
    best_model_name = "XGBoost"
    best_val_auc = xgb_val_auc
else:
    best_model = rf_best
    best_model_name = "RandomForest"
    best_val_auc = rf_val_auc

print(f"\nBest model: {best_model_name} (val AUC = {best_val_auc:.4f})")

# ──────────────────────────────────────────────────────────────────────────────
# 6. Evaluate best model on held-out test set
# ──────────────────────────────────────────────────────────────────────────────
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

test_acc  = accuracy_score(y_test, y_pred)
test_auc  = roc_auc_score(y_test, y_prob)
test_f1   = f1_score(y_test, y_pred)
test_cm   = confusion_matrix(y_test, y_pred)
test_report = classification_report(y_test, y_pred, target_names=["Did not survive", "Survived"])

print(f"\n=== Test Set Results ({best_model_name}) ===")
print(f"Accuracy : {test_acc:.4f}")
print(f"AUC-ROC  : {test_auc:.4f}")
print(f"F1 Score : {test_f1:.4f}")
print(f"Confusion matrix:\n{test_cm}")
print(f"\nClassification report:\n{test_report}")

# ──────────────────────────────────────────────────────────────────────────────
# 7. SHAP values for best model
# ──────────────────────────────────────────────────────────────────────────────
print("\n--- Computing SHAP values ---")
# Use TreeExplainer — works for both RF and XGBoost
explainer = shap.TreeExplainer(best_model)
# Compute on full training set for stable SHAP estimates
shap_values = explainer.shap_values(X_train)

# Handle SHAP output shapes across library versions:
#   list of 2 arrays (n_samples, n_features)  — older shap + RF
#   3D array (n_samples, n_features, n_classes) — newer shap + RF
#   2D array (n_samples, n_features)           — XGBoost
if isinstance(shap_values, list):
    shap_vals_class1 = shap_values[1]
elif shap_values.ndim == 3:
    shap_vals_class1 = shap_values[:, :, 1]
else:
    shap_vals_class1 = shap_values

# Mean absolute SHAP value per feature
mean_abs_shap = np.abs(shap_vals_class1).mean(axis=0)
shap_df = pd.DataFrame({
    "Feature": FEATURES,
    "MeanAbsSHAP": mean_abs_shap
}).sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
shap_df["Rank"] = shap_df.index + 1

print("\nTop 5 features by mean |SHAP|:")
print(shap_df.head(5).to_string(index=False))

# ──────────────────────────────────────────────────────────────────────────────
# 8. SHAP bar plot — top features
# ──────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
top_n = shap_df.head(7)
colors = ["#1565C0" if i < 5 else "#90A4AE" for i in range(len(top_n))]
bars = ax.barh(top_n["Feature"][::-1], top_n["MeanAbsSHAP"][::-1], color=colors[::-1],
               edgecolor="white", height=0.6)
ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
ax.set_title(f"Feature Importance — {best_model_name}\n(Mean Absolute SHAP Values, Training Set)",
             fontsize=12, fontweight="bold")
for bar, val in zip(bars, top_n["MeanAbsSHAP"][::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.4f}", va="center", fontsize=9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
shap_plot_path = os.path.join(OUT_DIR, "shap_feature_importance.png")
fig.savefig(shap_plot_path, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {shap_plot_path}")

# ──────────────────────────────────────────────────────────────────────────────
# 9. Save artefacts
# ──────────────────────────────────────────────────────────────────────────────
# 9a. Trained model pickle
model_path = os.path.join(OUT_DIR, "best_model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(best_model, f)
print(f"Saved model: {model_path}")

# 9b. Feature importance table (CSV)
fi_path = os.path.join(OUT_DIR, "feature_importance.csv")
shap_df.to_csv(fi_path, index=False)
print(f"Saved feature importance: {fi_path}")

# 9c. Classification report text
cr_path = os.path.join(OUT_DIR, "classification_report.txt")
with open(cr_path, "w") as f:
    f.write(f"Best Model: {best_model_name}\n")
    f.write(f"Best hyperparameters: {best_model.get_params()}\n\n")
    f.write(f"=== Validation Set ===\n")
    f.write(f"RF  val AUC: {rf_val_auc:.4f}  Acc: {rf_val_acc:.4f}\n")
    f.write(f"XGB val AUC: {xgb_val_auc:.4f}  Acc: {xgb_val_acc:.4f}\n\n")
    f.write(f"=== Test Set Results ({best_model_name}) ===\n")
    f.write(f"Accuracy : {test_acc:.4f}\n")
    f.write(f"AUC-ROC  : {test_auc:.4f}\n")
    f.write(f"F1 Score : {test_f1:.4f}\n\n")
    f.write(f"Confusion Matrix:\n{test_cm}\n\n")
    f.write(f"Classification Report:\n{test_report}\n")
print(f"Saved: {cr_path}")

# 9d. Save split info for the notebook
split_info_path = os.path.join(OUT_DIR, "split_info.txt")
with open(split_info_path, "w") as f:
    f.write(f"Train size: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)\n")
    f.write(f"Val size:   {len(X_val)} ({len(X_val)/len(df)*100:.1f}%)\n")
    f.write(f"Test size:  {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)\n")
    f.write(f"Train survival rate: {y_train.mean():.3f}\n")
    f.write(f"Val survival rate:   {y_val.mean():.3f}\n")
    f.write(f"Test survival rate:  {y_test.mean():.3f}\n")

# 9e. Save metrics JSON for technical writer
import json
metrics = {
    "best_model": best_model_name,
    "validation": {
        "rf_auc": round(rf_val_auc, 4),
        "rf_acc": round(rf_val_acc, 4),
        "xgb_auc": round(xgb_val_auc, 4),
        "xgb_acc": round(xgb_val_acc, 4),
    },
    "test": {
        "accuracy": round(test_acc, 4),
        "auc_roc": round(test_auc, 4),
        "f1": round(test_f1, 4),
        "confusion_matrix": test_cm.tolist(),
    },
    "top5_features": shap_df.head(5)[["Feature","MeanAbsSHAP"]].to_dict(orient="records"),
    "rf_best_params": rf_gs.best_params_,
    "xgb_best_params": xgb_gs.best_params_,
    "data_splits": {
        "train": len(X_train),
        "val": len(X_val),
        "test": len(X_test),
    }
}
metrics_path = os.path.join(OUT_DIR, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"Saved metrics: {metrics_path}")
print("\nML model scientist complete.")
