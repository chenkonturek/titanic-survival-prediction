# Exploratory Data Analysis Report
**Dataset:** `01_data_processed/titanic_clean.csv`
**Rows:** 891 | **Features:** 10

---

## 1. Descriptive Statistics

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

**Key observations:**
- **Age:** Mean 29.4 years, median 28 years, range 0–80.
- **Fare:** Highly right-skewed (mean £32.2, median £14.5); a log transform is useful for modeling.
- **Sex:** 577 male (64.8%), 314 female (35.2%).
- **FamilySize:** Most passengers (537, 60.3%) traveled alone.
- **Overall survival rate:** 38.4%.

---

## 2. Survival Rates by Key Features

### 2.1 By Passenger Class (Pclass)
| Class | Survival Rate |
|---|---|
| 1st | 63.0% |
| 2nd | 47.3% |
| 3rd | 24.2% |

**Insight:** First-class passengers survived at nearly 3x the rate of third-class passengers. Class correlates strongly with access to lifeboats (deck location) and evacuation priority.

### 2.2 By Sex
| Sex | Survival Rate |
|---|---|
| Male | 18.9% |
| Female | 74.2% |

**Insight:** The "women and children first" evacuation protocol is clearly reflected in the data — females survived at 3.9x the male rate.

### 2.3 By Age Group
| Age Group | Count | Survival Rate |
|---|---|---|
| Child (<18) | 113 | 54.0% |
| Adult (18-60) | 756 | 36.5% |
| Senior (>60) | 22 | 22.7% |

**Insight:** Children had the highest survival rate, consistent with evacuation priority. Survivors had a slightly lower median age (28.0) than non-survivors (28.0).

### 2.4 By Family Size Group
| Family Group | Count | Survival Rate |
|---|---|---|
| Alone (1) | 537 | 30.4% |
| Small (2-4) | 292 | 57.9% |
| Large (5+) | 62 | 16.1% |

**Insight:** Passengers traveling in small families had the highest survival rate. Solo travelers and large families fared worst — large families may have had difficulty evacuating together.

---

## 3. Correlation Analysis

### Correlations with `Survived`
| Feature | Correlation |
|---|---|
| `Sex` | +0.543 |
| `Pclass` | -0.338 |
| `Fare` | +0.257 |
| `IsAlone` | -0.203 |
| `Embarked` | +0.107 |
| `Age` | -0.065 |
| `FamilySize` | +0.017 |

**Key takeaways:**
- `Sex` has the strongest positive correlation with survival (+0.543) — being female is the single strongest predictor.
- `Pclass` has a strong negative correlation (-0.338) — higher class number (lower class) means lower survival.
- `Fare` is positively correlated (+0.257) — wealthier passengers survived at higher rates, partly mediated by Pclass.
- `Age` has a weak negative correlation (-0.065).
- `IsAlone` is negatively correlated (-0.203) — traveling alone reduced survival odds.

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

1. **Sex is the dominant feature.** Female survival (74.2%) vs. male (18.9%) — this feature alone provides strong separation.
2. **Pclass is a powerful proxy for socioeconomic status.** 1st class: 63.0%, 3rd class: 24.2%.
3. **Fare distribution is extremely right-skewed** — consider log transformation or tree-based models that handle skew natively.
4. **Age matters primarily for children** — the child survival premium is clear; otherwise age has weaker signal.
5. **FamilySize has a non-linear relationship** with survival — small families outperform both solo travelers and large groups. This suggests interaction terms or tree splits may capture this better than linear models.
6. **IsAlone is a useful binary distillation** of the family size effect and simplifies the feature space.
7. **Low multi-collinearity concerns** — no two features are correlated above 0.7 with each other (besides FamilySize/IsAlone by construction, r = -0.69).
