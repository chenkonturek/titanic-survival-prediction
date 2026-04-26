"""
Data Engineer Agent
Cleans and preprocesses titanic_raw.csv and saves outputs to 01_data_processed/.
"""
import pandas as pd
import numpy as np
import os

RAW_PATH = "/Users/chen/PycharmProjects/claude-demo/titanic_project/00_data/raw/titanic_raw.csv"
OUT_DIR = "/Users/chen/PycharmProjects/claude-demo/titanic_project/01_data_processed"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(RAW_PATH)
original_shape = df.shape
print(f"Loaded: {original_shape}")

# ── Audit before cleaning ─────────────────────────────────────────────────────
missing_before = df.isnull().sum()
print("Missing values (before):\n", missing_before[missing_before > 0])

# ── 1. Drop Cabin (>77 % missing) ─────────────────────────────────────────────
cabin_missing_pct = df["Cabin"].isnull().mean() * 100
df.drop(columns=["Cabin"], inplace=True)

# ── 2. Impute Age with median ─────────────────────────────────────────────────
age_median = df["Age"].median()
age_missing_count = df["Age"].isnull().sum()
df["Age"] = df["Age"].fillna(age_median)

# ── 3. Fill missing Embarked with mode ────────────────────────────────────────
embarked_missing_count = df["Embarked"].isnull().sum()
embarked_mode = df["Embarked"].mode()[0]          # 'S'
df["Embarked"] = df["Embarked"].fillna(embarked_mode)

# ── 4. Encode Sex: male=0, female=1 ──────────────────────────────────────────
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# ── 5. Encode Embarked: S=0, C=1, Q=2 ────────────────────────────────────────
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# ── 6. Feature engineering ────────────────────────────────────────────────────
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# ── 7. Drop unnecessary columns ──────────────────────────────────────────────
df.drop(columns=["Name", "Ticket", "PassengerId", "SibSp", "Parch"], inplace=True)

# ── Save cleaned CSV ──────────────────────────────────────────────────────────
clean_path = os.path.join(OUT_DIR, "titanic_clean.csv")
df.to_csv(clean_path, index=False)
print(f"Saved cleaned data: {clean_path} — shape {df.shape}")
print("Columns:", df.columns.tolist())
print("\nSample:\n", df.head())
print("\nMissing after cleaning:\n", df.isnull().sum())

# ── Descriptive stats snapshot ────────────────────────────────────────────────
desc = df.describe()

# ── Write engineering report ──────────────────────────────────────────────────
report_path = os.path.join(OUT_DIR, "data_engineering_report.md")
report = f"""# Data Engineering Report

## Dataset Overview
- **Source file:** `00_data/raw/titanic_raw.csv`
- **Original shape:** {original_shape[0]} rows x {original_shape[1]} columns
- **Cleaned shape:** {df.shape[0]} rows x {df.shape[1]} columns

## Transformations Applied

### 1. Dropped `Cabin` Column
- **Reason:** {cabin_missing_pct:.1f}% of values were missing — too sparse to impute reliably.
- **Action:** Column removed entirely.

### 2. Imputed Missing `Age` Values
- **Missing count before imputation:** {age_missing_count} ({age_missing_count/original_shape[0]*100:.1f}% of rows)
- **Strategy:** Replaced with the median age = **{age_median:.1f} years**
- **Rationale:** Median is robust to outliers caused by the wide age distribution in the dataset.

### 3. Filled Missing `Embarked` Values
- **Missing count:** {embarked_missing_count} rows
- **Strategy:** Filled with the mode value = **'{embarked_mode}'** (Southampton), encoded as 0.
- **Rationale:** Only 2 values missing; mode fill preserves the dominant embarkation port.

### 4. Encoded `Sex` as Binary
- `male` → **0**, `female` → **1**
- Enables direct use as a numeric feature in ML models.

### 5. Encoded `Embarked` as Numeric
- `S` (Southampton) → **0**, `C` (Cherbourg) → **1**, `Q` (Queenstown) → **2**

### 6. Engineered `FamilySize`
- Formula: `FamilySize = SibSp + Parch + 1`
- Captures total traveling party size including the passenger themselves.
- Range in cleaned data: {int(df['FamilySize'].min())} – {int(df['FamilySize'].max())}

### 7. Engineered `IsAlone`
- Formula: `IsAlone = 1 if FamilySize == 1 else 0`
- {int(df['IsAlone'].sum())} passengers ({df['IsAlone'].mean()*100:.1f}%) were traveling alone.

### 8. Dropped Redundant Columns
Removed: `Name`, `Ticket`, `PassengerId`, `SibSp`, `Parch`
- `Name` and `Ticket` are identifiers with no predictive value in raw form.
- `PassengerId` is an index column.
- `SibSp` and `Parch` are superseded by the engineered `FamilySize` / `IsAlone` features.

## Final Feature Set
| Feature | Type | Description |
|---|---|---|
| `Survived` | Binary (target) | 0 = did not survive, 1 = survived |
| `Pclass` | Ordinal (1–3) | Passenger ticket class |
| `Sex` | Binary (0/1) | 0 = male, 1 = female |
| `Age` | Continuous | Passenger age in years (median-imputed) |
| `Fare` | Continuous | Ticket fare in GBP |
| `Embarked` | Nominal (0–2) | Port of embarkation |
| `FamilySize` | Integer | Total family members aboard + self |
| `IsAlone` | Binary (0/1) | 1 if traveling alone |

## Data Quality After Cleaning
- **Missing values:** {df.isnull().sum().sum()} (zero remaining)
- **Duplicates:** {df.duplicated().sum()}
- **Survival rate:** {df['Survived'].mean()*100:.1f}%

## Descriptive Statistics
```
{desc.to_string()}
```
"""

with open(report_path, "w") as f:
    f.write(report)
print(f"\nReport saved: {report_path}")
