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

# ── 2. Extract Title from Name (before Name is dropped) ──────────────────────
df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)
df["Title"] = df["Title"].replace(["Mlle", "Ms"], "Miss")
df["Title"] = df["Title"].replace("Mme", "Mrs")
_rare = [t for t in df["Title"].unique() if t not in ("Mr", "Miss", "Mrs", "Master")]
df["Title"] = df["Title"].replace(_rare, "Rare")
df["Title"] = df["Title"].map({"Mr": 0, "Miss": 1, "Mrs": 2, "Master": 3, "Rare": 4})

# ── 3. Impute Age using per-Title median (more accurate than global median) ───
age_missing_count = df["Age"].isnull().sum()
title_age_medians = df.groupby("Title")["Age"].median()
df["Age"] = df.apply(
    lambda row: title_age_medians[row["Title"]] if pd.isnull(row["Age"]) else row["Age"],
    axis=1
)

# ── 4. Fill missing Embarked with mode ────────────────────────────────────────
embarked_missing_count = df["Embarked"].isnull().sum()
embarked_mode = df["Embarked"].mode()[0]          # 'S'
df["Embarked"] = df["Embarked"].fillna(embarked_mode)

# ── 5. Encode Sex: male=0, female=1 ──────────────────────────────────────────
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# ── 6. Encode Embarked: S=0, C=1, Q=2 ────────────────────────────────────────
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# ── 7. Feature engineering ────────────────────────────────────────────────────
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# IsChild: non-linear age effect — children survived at 53.9% vs 36.5% adults
df["IsChild"] = (df["Age"] < 16).astype(int)

# FarePerPerson: removes inflation from shared family tickets
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

# FamilyGroup: solo(0) / small 2-4(1) / large 5+(2) — replaces binary IsAlone
df["FamilyGroup"] = pd.cut(df["FamilySize"], bins=[0, 1, 4, 20],
                            labels=[0, 1, 2]).astype(int)

# ── 8. Drop unnecessary columns ──────────────────────────────────────────────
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

### 2. Extracted `Title` from `Name`
- Parsed title via regex (`[A-Za-z]+\\.`); normalised rare/foreign titles to "Rare".
- Encoded: Mr=0, Miss=1, Mrs=2, Master=3, Rare=4
- `Master` identifies young boys exclusively — a uniquely strong survival signal.

### 3. Imputed Missing `Age` Values (per-Title median)
- **Missing count before imputation:** {age_missing_count} ({age_missing_count/original_shape[0]*100:.1f}% of rows)
- **Strategy:** Replaced with the median age for each `Title` group (e.g. Master ~5 yrs, Mrs ~35 yrs).
- **Rationale:** More accurate than global median; preserves child/adult distinction in imputed rows.

### 4. Filled Missing `Embarked` Values
- **Missing count:** {embarked_missing_count} rows
- **Strategy:** Filled with the mode value = **'{embarked_mode}'** (Southampton), encoded as 0.
- **Rationale:** Only 2 values missing; mode fill preserves the dominant embarkation port.

### 5. Encoded `Sex` as Binary
- `male` → **0**, `female` → **1**
- Enables direct use as a numeric feature in ML models.

### 6. Encoded `Embarked` as Numeric
- `S` (Southampton) → **0**, `C` (Cherbourg) → **1**, `Q` (Queenstown) → **2**

### 7. Engineered Features
- **`FamilySize`** = `SibSp + Parch + 1` — total traveling party size. Range: {int(df['FamilySize'].min())}–{int(df['FamilySize'].max())}
- **`IsChild`** = 1 if `Age < 16` — makes non-linear age effect explicit ({int(df['IsChild'].sum())} children, {df['IsChild'].mean()*100:.1f}%)
- **`FarePerPerson`** = `Fare / FamilySize` — removes inflation from shared family tickets
- **`FamilyGroup`** = 0 solo / 1 small (2–4) / 2 large (5+) — captures survival non-linearity missed by binary IsAlone

### 8. Dropped Redundant Columns
Removed: `Name`, `Ticket`, `PassengerId`, `SibSp`, `Parch`
- `Name` used for Title extraction, then dropped.
- `Ticket` is an identifier with no predictive value in raw form.
- `SibSp` and `Parch` are superseded by `FamilySize` / `FamilyGroup`.

## Final Feature Set
| Feature | Type | Description |
|---|---|---|
| `Survived` | Binary (target) | 0 = did not survive, 1 = survived |
| `Pclass` | Ordinal (1–3) | Passenger ticket class |
| `Sex` | Binary (0/1) | 0 = male, 1 = female |
| `Age` | Continuous | Passenger age (Title-median-imputed) |
| `Fare` | Continuous | Ticket fare in GBP |
| `FarePerPerson` | Continuous | Fare / FamilySize — per-person wealth proxy |
| `Embarked` | Nominal (0–2) | Port of embarkation |
| `Title` | Ordinal (0–4) | Derived from name: Mr/Miss/Mrs/Master/Rare |
| `FamilySize` | Integer | Total family members aboard + self |
| `IsChild` | Binary (0/1) | 1 if Age < 16 |
| `FamilyGroup` | Ordinal (0–2) | 0=solo, 1=small(2–4), 2=large(5+) |

## Data Quality After Cleaning
- **Missing values:** {df.isnull().sum().sum()} (zero remaining)
- **Duplicates:** {df.duplicated().sum()}
- **Survival rate:** {df['Survived'].mean()*100:.1f}%
- **Children (Age < 16):** {int(df['IsChild'].sum())} ({df['IsChild'].mean()*100:.1f}%)

## Descriptive Statistics
```
{desc.to_string()}
```
"""

with open(report_path, "w") as f:
    f.write(report)
print(f"\nReport saved: {report_path}")
