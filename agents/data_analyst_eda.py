"""
Data Analyst EDA Agent
Reads titanic_clean.csv, produces descriptive stats, survival breakdowns, and visualisations.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

CLEAN_PATH = "/Users/chen/PycharmProjects/claude-demo/titanic_project/01_data_processed/titanic_clean.csv"
OUT_DIR = "/Users/chen/PycharmProjects/claude-demo/titanic_project/02_eda"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

df = pd.read_csv(CLEAN_PATH)
print(f"Loaded: {df.shape}")

# ──────────────────────────────────────────────────────────────────────────────
# 1. Descriptive statistics
# ──────────────────────────────────────────────────────────────────────────────
desc = df.describe()
print("Descriptive stats:\n", desc)

# ──────────────────────────────────────────────────────────────────────────────
# 2. Survival rates by key features
# ──────────────────────────────────────────────────────────────────────────────
surv_overall = df["Survived"].mean()

surv_by_pclass = df.groupby("Pclass")["Survived"].mean().rename("SurvivalRate")
surv_by_sex = df.groupby("Sex")["Survived"].mean().rename("SurvivalRate")
sex_label = {0: "Male", 1: "Female"}

# Age buckets: child (<18), adult (18-60), senior (>60)
def age_bucket(age):
    if age < 18:
        return "Child (<18)"
    elif age <= 60:
        return "Adult (18-60)"
    else:
        return "Senior (>60)"

df["AgeBucket"] = df["Age"].apply(age_bucket)
surv_by_age_bucket = df.groupby("AgeBucket")["Survived"].mean().rename("SurvivalRate")

# FamilySize groups: alone, small (2-4), large (5+)
def family_group(fs):
    if fs == 1:
        return "Alone (1)"
    elif fs <= 4:
        return "Small (2-4)"
    else:
        return "Large (5+)"

df["FamilySizeGroup"] = df["FamilySize"].apply(family_group)
surv_by_family = df.groupby("FamilySizeGroup")["Survived"].mean().rename("SurvivalRate")

print("\nSurvival by Pclass:\n", surv_by_pclass)
print("\nSurvival by Sex:\n", surv_by_sex)
print("\nSurvival by AgeBucket:\n", surv_by_age_bucket)
print("\nSurvival by FamilySizeGroup:\n", surv_by_family)

# ──────────────────────────────────────────────────────────────────────────────
# 3. Correlation Heatmap
# ──────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
numeric_cols = ["Survived", "Pclass", "Sex", "Age", "Fare", "Embarked", "FamilySize", "IsAlone"]
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
heatmap_path = os.path.join(OUT_DIR, "correlation_heatmap.png")
fig.savefig(heatmap_path, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {heatmap_path}")

# ──────────────────────────────────────────────────────────────────────────────
# 4. Survival Rate Bar Charts by Key Features
# ──────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Pclass
pclass_labels = {1: "1st", 2: "2nd", 3: "3rd"}
ax = axes[0, 0]
rates = surv_by_pclass.reset_index()
rates["Pclass"] = rates["Pclass"].map(pclass_labels)
bars = ax.bar(rates["Pclass"], rates["SurvivalRate"], color=["#2196F3", "#4CAF50", "#F44336"], edgecolor="white", width=0.5)
ax.set_title("Survival Rate by Passenger Class", fontweight="bold")
ax.set_xlabel("Passenger Class")
ax.set_ylabel("Survival Rate")
ax.set_ylim(0, 1)
for bar, val in zip(bars, rates["SurvivalRate"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{val:.1%}", ha="center", fontsize=10)
ax.axhline(surv_overall, color="gray", linestyle="--", linewidth=1, label=f"Overall ({surv_overall:.1%})")
ax.legend(fontsize=9)

# Sex
ax = axes[0, 1]
rates_sex = surv_by_sex.reset_index()
rates_sex["Sex"] = rates_sex["Sex"].map(sex_label)
bars = ax.bar(rates_sex["Sex"], rates_sex["SurvivalRate"], color=["#2196F3", "#E91E63"], edgecolor="white", width=0.5)
ax.set_title("Survival Rate by Sex", fontweight="bold")
ax.set_xlabel("Sex")
ax.set_ylabel("Survival Rate")
ax.set_ylim(0, 1)
for bar, val in zip(bars, rates_sex["SurvivalRate"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{val:.1%}", ha="center", fontsize=10)
ax.axhline(surv_overall, color="gray", linestyle="--", linewidth=1, label=f"Overall ({surv_overall:.1%})")
ax.legend(fontsize=9)

# Age bucket
age_order = ["Child (<18)", "Adult (18-60)", "Senior (>60)"]
ax = axes[1, 0]
rates_age = surv_by_age_bucket.reindex(age_order).reset_index()
colors_age = ["#9C27B0", "#FF9800", "#607D8B"]
bars = ax.bar(rates_age["AgeBucket"], rates_age["SurvivalRate"], color=colors_age, edgecolor="white", width=0.5)
ax.set_title("Survival Rate by Age Group", fontweight="bold")
ax.set_xlabel("Age Group")
ax.set_ylabel("Survival Rate")
ax.set_ylim(0, 1)
for bar, val in zip(bars, rates_age["SurvivalRate"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{val:.1%}", ha="center", fontsize=10)
ax.axhline(surv_overall, color="gray", linestyle="--", linewidth=1, label=f"Overall ({surv_overall:.1%})")
ax.legend(fontsize=9)

# Family size group
family_order = ["Alone (1)", "Small (2-4)", "Large (5+)"]
ax = axes[1, 1]
rates_fam = surv_by_family.reindex(family_order).reset_index()
bars = ax.bar(rates_fam["FamilySizeGroup"], rates_fam["SurvivalRate"],
              color=["#00BCD4", "#8BC34A", "#FF5722"], edgecolor="white", width=0.5)
ax.set_title("Survival Rate by Family Size Group", fontweight="bold")
ax.set_xlabel("Family Size Group")
ax.set_ylabel("Survival Rate")
ax.set_ylim(0, 1)
for bar, val in zip(bars, rates_fam["SurvivalRate"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{val:.1%}", ha="center", fontsize=10)
ax.axhline(surv_overall, color="gray", linestyle="--", linewidth=1, label=f"Overall ({surv_overall:.1%})")
ax.legend(fontsize=9)

fig.suptitle("Titanic Survival Rates by Key Features", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
bar_path = os.path.join(OUT_DIR, "survival_rate_bar_charts.png")
fig.savefig(bar_path, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {bar_path}")

# ──────────────────────────────────────────────────────────────────────────────
# 5. Age Distribution by Survival
# ──────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
for val, label, color in [(0, "Did not survive", "#F44336"), (1, "Survived", "#4CAF50")]:
    subset = df[df["Survived"] == val]["Age"]
    ax.hist(subset, bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
ax.set_title("Age Distribution by Survival (Overlapping)", fontweight="bold")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Passenger Count")
ax.legend()

ax = axes[1]
survived_ages = [df[df["Survived"] == 0]["Age"], df[df["Survived"] == 1]["Age"]]
bplot = ax.boxplot(survived_ages, labels=["Did not survive", "Survived"],
                   patch_artist=True, notch=False,
                   boxprops=dict(facecolor="#E3F2FD"),
                   medianprops=dict(color="#1565C0", linewidth=2))
bplot["boxes"][1].set_facecolor("#E8F5E9")
ax.set_title("Age Distribution by Survival (Box Plot)", fontweight="bold")
ax.set_xlabel("Survival Outcome")
ax.set_ylabel("Age (years)")

fig.suptitle("Age Distribution by Survival Status", fontsize=13, fontweight="bold")
plt.tight_layout()
age_dist_path = os.path.join(OUT_DIR, "age_distribution_by_survival.png")
fig.savefig(age_dist_path, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {age_dist_path}")

# ──────────────────────────────────────────────────────────────────────────────
# 6. Fare Distribution by Survival
# ──────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ax = axes[0]
for val, label, color in [(0, "Did not survive", "#F44336"), (1, "Survived", "#4CAF50")]:
    subset = df[df["Survived"] == val]["Fare"]
    ax.hist(subset, bins=40, alpha=0.6, label=label, color=color, edgecolor="white")
ax.set_title("Fare Distribution by Survival (Overlapping)", fontweight="bold")
ax.set_xlabel("Fare (GBP)")
ax.set_ylabel("Passenger Count")
ax.set_xlim(0, 300)
ax.legend()

ax = axes[1]
for val, label, color in [(0, "Did not survive", "#F44336"), (1, "Survived", "#4CAF50")]:
    subset = df[df["Survived"] == val]["Fare"]
    ax.hist(np.log1p(subset), bins=30, alpha=0.6, label=label, color=color, edgecolor="white")
ax.set_title("Log(Fare+1) Distribution by Survival", fontweight="bold")
ax.set_xlabel("log(Fare + 1)")
ax.set_ylabel("Passenger Count")
ax.legend()

fig.suptitle("Fare Distribution by Survival Status", fontsize=13, fontweight="bold")
plt.tight_layout()
fare_dist_path = os.path.join(OUT_DIR, "fare_distribution_by_survival.png")
fig.savefig(fare_dist_path, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {fare_dist_path}")

# ──────────────────────────────────────────────────────────────────────────────
# 7. Write EDA report
# ──────────────────────────────────────────────────────────────────────────────

# Extra computed stats for report
age_surv_0 = df[df["Survived"] == 0]["Age"].median()
age_surv_1 = df[df["Survived"] == 1]["Age"].median()
fare_surv_0 = df[df["Survived"] == 0]["Fare"].median()
fare_surv_1 = df[df["Survived"] == 1]["Fare"].median()
n_male = (df["Sex"] == 0).sum()
n_female = (df["Sex"] == 1).sum()
n_alone = df["IsAlone"].sum()
age_bucket_counts = df["AgeBucket"].value_counts()
family_counts = df["FamilySizeGroup"].value_counts()

# Correlations with Survived
corr_with_survived = df[numeric_cols].corr()["Survived"].drop("Survived").sort_values(key=abs, ascending=False)

report_path = os.path.join(OUT_DIR, "eda_report.md")
report = f"""# Exploratory Data Analysis Report
**Dataset:** `01_data_processed/titanic_clean.csv`
**Rows:** {df.shape[0]} | **Features:** {df.shape[1]}

---

## 1. Descriptive Statistics

```
{desc.to_string()}
```

**Key observations:**
- **Age:** Mean {df['Age'].mean():.1f} years, median {df['Age'].median():.0f} years, range {df['Age'].min():.0f}–{df['Age'].max():.0f}.
- **Fare:** Highly right-skewed (mean £{df['Fare'].mean():.1f}, median £{df['Fare'].median():.1f}); a log transform is useful for modeling.
- **Sex:** {n_male} male ({n_male/len(df)*100:.1f}%), {n_female} female ({n_female/len(df)*100:.1f}%).
- **FamilySize:** Most passengers ({n_alone}, {n_alone/len(df)*100:.1f}%) traveled alone.
- **Overall survival rate:** {surv_overall*100:.1f}%.

---

## 2. Survival Rates by Key Features

### 2.1 By Passenger Class (Pclass)
| Class | Survival Rate |
|---|---|
| 1st | {surv_by_pclass[1]:.1%} |
| 2nd | {surv_by_pclass[2]:.1%} |
| 3rd | {surv_by_pclass[3]:.1%} |

**Insight:** First-class passengers survived at nearly 3x the rate of third-class passengers. Class correlates strongly with access to lifeboats (deck location) and evacuation priority.

### 2.2 By Sex
| Sex | Survival Rate |
|---|---|
| Male | {surv_by_sex[0]:.1%} |
| Female | {surv_by_sex[1]:.1%} |

**Insight:** The "women and children first" evacuation protocol is clearly reflected in the data — females survived at {surv_by_sex[1]/surv_by_sex[0]:.1f}x the male rate.

### 2.3 By Age Group
| Age Group | Count | Survival Rate |
|---|---|---|
| Child (<18) | {age_bucket_counts.get('Child (<18)', 0)} | {surv_by_age_bucket.get('Child (<18)', 0):.1%} |
| Adult (18-60) | {age_bucket_counts.get('Adult (18-60)', 0)} | {surv_by_age_bucket.get('Adult (18-60)', 0):.1%} |
| Senior (>60) | {age_bucket_counts.get('Senior (>60)', 0)} | {surv_by_age_bucket.get('Senior (>60)', 0):.1%} |

**Insight:** Children had the highest survival rate, consistent with evacuation priority. Survivors had a slightly lower median age ({age_surv_1:.1f}) than non-survivors ({age_surv_0:.1f}).

### 2.4 By Family Size Group
| Family Group | Count | Survival Rate |
|---|---|---|
| Alone (1) | {family_counts.get('Alone (1)', 0)} | {surv_by_family.get('Alone (1)', 0):.1%} |
| Small (2-4) | {family_counts.get('Small (2-4)', 0)} | {surv_by_family.get('Small (2-4)', 0):.1%} |
| Large (5+) | {family_counts.get('Large (5+)', 0)} | {surv_by_family.get('Large (5+)', 0):.1%} |

**Insight:** Passengers traveling in small families had the highest survival rate. Solo travelers and large families fared worst — large families may have had difficulty evacuating together.

---

## 3. Correlation Analysis

### Correlations with `Survived`
| Feature | Correlation |
|---|---|
{chr(10).join(f'| `{feat}` | {val:+.3f} |' for feat, val in corr_with_survived.items())}

**Key takeaways:**
- `Sex` has the strongest positive correlation with survival (+{corr_with_survived['Sex']:.3f}) — being female is the single strongest predictor.
- `Pclass` has a strong negative correlation ({corr_with_survived['Pclass']:.3f}) — higher class number (lower class) means lower survival.
- `Fare` is positively correlated ({corr_with_survived['Fare']:+.3f}) — wealthier passengers survived at higher rates, partly mediated by Pclass.
- `Age` has a weak negative correlation ({corr_with_survived['Age']:+.3f}).
- `IsAlone` is negatively correlated ({corr_with_survived['IsAlone']:+.3f}) — traveling alone reduced survival odds.

---

## 4. Visualizations Produced

| File | Description |
|---|---|
| `correlation_heatmap.png` | Full feature correlation matrix (lower triangle) |
| `survival_rate_bar_charts.png` | 2×2 grid: survival rates by Pclass, Sex, Age group, Family size group |
| `age_distribution_by_survival.png` | Overlapping histogram + box plot of age by survival |
| `fare_distribution_by_survival.png` | Fare distribution (raw + log-transformed) by survival |

---

## 5. Key EDA Insights for Modeling

1. **Sex is the dominant feature.** Female survival ({surv_by_sex[1]:.1%}) vs. male ({surv_by_sex[0]:.1%}) — this feature alone provides strong separation.
2. **Pclass is a powerful proxy for socioeconomic status.** 1st class: {surv_by_pclass[1]:.1%}, 3rd class: {surv_by_pclass[3]:.1%}.
3. **Fare distribution is extremely right-skewed** — consider log transformation or tree-based models that handle skew natively.
4. **Age matters primarily for children** — the child survival premium is clear; otherwise age has weaker signal.
5. **FamilySize has a non-linear relationship** with survival — small families outperform both solo travelers and large groups. This suggests interaction terms or tree splits may capture this better than linear models.
6. **IsAlone is a useful binary distillation** of the family size effect and simplifies the feature space.
7. **Low multi-collinearity concerns** — no two features are correlated above 0.7 with each other (besides FamilySize/IsAlone by construction, r = {df[['FamilySize','IsAlone']].corr().iloc[0,1]:.2f}).
"""

with open(report_path, "w") as f:
    f.write(report)
print(f"\nEDA report saved: {report_path}")
print("All EDA outputs complete.")
