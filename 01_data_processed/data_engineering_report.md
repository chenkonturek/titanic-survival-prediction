# Data Engineering Report

## Dataset Overview
- **Source file:** `00_data/raw/titanic_raw.csv`
- **Original shape:** 891 rows x 12 columns
- **Cleaned shape:** 891 rows x 8 columns

## Transformations Applied

### 1. Dropped `Cabin` Column
- **Reason:** 77.1% of values were missing — too sparse to impute reliably.
- **Action:** Column removed entirely.

### 2. Imputed Missing `Age` Values
- **Missing count before imputation:** 177 (19.9% of rows)
- **Strategy:** Replaced with the median age = **28.0 years**
- **Rationale:** Median is robust to outliers caused by the wide age distribution in the dataset.

### 3. Filled Missing `Embarked` Values
- **Missing count:** 2 rows
- **Strategy:** Filled with the mode value = **'S'** (Southampton), encoded as 0.
- **Rationale:** Only 2 values missing; mode fill preserves the dominant embarkation port.

### 4. Encoded `Sex` as Binary
- `male` → **0**, `female` → **1**
- Enables direct use as a numeric feature in ML models.

### 5. Encoded `Embarked` as Numeric
- `S` (Southampton) → **0**, `C` (Cherbourg) → **1**, `Q` (Queenstown) → **2**

### 6. Engineered `FamilySize`
- Formula: `FamilySize = SibSp + Parch + 1`
- Captures total traveling party size including the passenger themselves.
- Range in cleaned data: 1 – 11

### 7. Engineered `IsAlone`
- Formula: `IsAlone = 1 if FamilySize == 1 else 0`
- 537 passengers (60.3%) were traveling alone.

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
- **Missing values:** 0 (zero remaining)
- **Duplicates:** 117
- **Survival rate:** 38.4%

## Descriptive Statistics
```
         Survived      Pclass         Sex         Age        Fare    Embarked  FamilySize     IsAlone
count  891.000000  891.000000  891.000000  891.000000  891.000000  891.000000  891.000000  891.000000
mean     0.383838    2.308642    0.352413   29.361582   32.204208    0.361392    1.904602    0.602694
std      0.486592    0.836071    0.477990   13.019697   49.693429    0.635673    1.613459    0.489615
min      0.000000    1.000000    0.000000    0.420000    0.000000    0.000000    1.000000    0.000000
25%      0.000000    2.000000    0.000000   22.000000    7.910400    0.000000    1.000000    0.000000
50%      0.000000    3.000000    0.000000   28.000000   14.454200    0.000000    1.000000    1.000000
75%      1.000000    3.000000    1.000000   35.000000   31.000000    1.000000    2.000000    1.000000
max      1.000000    3.000000    1.000000   80.000000  512.329200    2.000000   11.000000    1.000000
```
