# Data Engineering Report

## Dataset Overview
- **Source file:** `00_data/raw/titanic_raw.csv`
- **Original shape:** 891 rows x 12 columns
- **Cleaned shape:** 891 rows x 11 columns

## Transformations Applied

### 1. Dropped `Cabin` Column
- **Reason:** 77.1% of values were missing — too sparse to impute reliably.
- **Action:** Column removed entirely.

### 2. Extracted `Title` from `Name`
- Parsed title via regex (`[A-Za-z]+\.`); normalised rare/foreign titles to "Rare".
- Encoded: Mr=0, Miss=1, Mrs=2, Master=3, Rare=4
- `Master` identifies young boys exclusively — a uniquely strong survival signal.

### 3. Imputed Missing `Age` Values (per-Title median)
- **Missing count before imputation:** 177 (19.9% of rows)
- **Strategy:** Replaced with the median age for each `Title` group (e.g. Master ~5 yrs, Mrs ~35 yrs).
- **Rationale:** More accurate than global median; preserves child/adult distinction in imputed rows.

### 4. Filled Missing `Embarked` Values
- **Missing count:** 2 rows
- **Strategy:** Filled with the mode value = **'S'** (Southampton), encoded as 0.
- **Rationale:** Only 2 values missing; mode fill preserves the dominant embarkation port.

### 5. Encoded `Sex` as Binary
- `male` → **0**, `female` → **1**
- Enables direct use as a numeric feature in ML models.

### 6. Encoded `Embarked` as Numeric
- `S` (Southampton) → **0**, `C` (Cherbourg) → **1**, `Q` (Queenstown) → **2**

### 7. Engineered Features
- **`FamilySize`** = `SibSp + Parch + 1` — total traveling party size. Range: 1–11
- **`IsChild`** = 1 if `Age < 16` — makes non-linear age effect explicit (87 children, 9.8%)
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
- **Missing values:** 0 (zero remaining)
- **Duplicates:** 113
- **Survival rate:** 38.4%
- **Children (Age < 16):** 87 (9.8%)

## Descriptive Statistics
```
         Survived      Pclass         Sex         Age        Fare    Embarked       Title  FamilySize     IsChild  FarePerPerson  FamilyGroup
count  891.000000  891.000000  891.000000  891.000000  891.000000  891.000000  891.000000  891.000000  891.000000     891.000000   891.000000
mean     0.383838    2.308642    0.352413   29.392447   32.204208    0.361392    0.728395    1.904602    0.097643      19.916375     0.466891
std      0.486592    0.836071    0.477990   13.268389   49.693429    0.635673    1.030039    1.613459    0.296998      35.841257     0.623305
min      0.000000    1.000000    0.000000    0.420000    0.000000    0.000000    0.000000    1.000000    0.000000       0.000000     0.000000
25%      0.000000    2.000000    0.000000   21.000000    7.910400    0.000000    0.000000    1.000000    0.000000       7.250000     0.000000
50%      0.000000    3.000000    0.000000   30.000000   14.454200    0.000000    0.000000    1.000000    0.000000       8.300000     0.000000
75%      1.000000    3.000000    1.000000   35.000000   31.000000    1.000000    1.000000    2.000000    0.000000      23.666667     1.000000
max      1.000000    3.000000    1.000000   80.000000  512.329200    2.000000    4.000000   11.000000    1.000000     512.329200     2.000000
```
