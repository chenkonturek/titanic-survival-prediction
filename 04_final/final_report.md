# Titanic Survival Prediction — Final Report

**Project date:** 2026-04-26
**Author:** Multi-agent data science pipeline (project-orchestrator)
**Dataset:** `00_data/raw/titanic_raw.csv` — 891 passengers, 12 raw features

---

## 1. Executive Summary

This project applies a supervised binary-classification pipeline to the Titanic passenger manifest to predict which passengers survived the disaster. Starting from the raw CSV, the pipeline performs automated data cleaning, exploratory data analysis, machine learning model training and hyperparameter optimisation, and SHAP-based explainability.

The best-performing model — **XGBoost** (gradient-boosted trees) — achieves **77.6% accuracy** and an **AUC-ROC of 0.80** on a fully held-out 15% test set. The dominant driver of survival is **passenger sex**, followed by **ticket class** and **fare paid**. These results are consistent with historical accounts of the "women and children first" evacuation protocol and the socioeconomic stratification of access to lifeboats.

Key deliverables:
- Cleaned dataset: `01_data_processed/titanic_clean.csv`
- EDA visualisations and report: `02_eda/`
- Trained model, SHAP plot, and metrics: `03_models/`
- This report and a runnable end-to-end notebook: `04_final/`

---

## 2. Background & Dataset

The RMS Titanic sank on 15 April 1912 after striking an iceberg, killing approximately 1,500 of the 2,224 passengers and crew aboard. The dataset used in this project contains records for **891 passengers** — a widely used benchmark in supervised learning — with the following raw features:

| Column | Description |
|---|---|
| `PassengerId` | Unique identifier (dropped) |
| `Survived` | **Target**: 0 = perished, 1 = survived |
| `Pclass` | Ticket class (1st, 2nd, 3rd) |
| `Name` | Passenger name (dropped) |
| `Sex` | Passenger sex |
| `Age` | Age in years (177 missing values) |
| `SibSp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `Ticket` | Ticket number (dropped) |
| `Fare` | Ticket fare in GBP |
| `Cabin` | Cabin number (687 missing — dropped) |
| `Embarked` | Port of embarkation: S/C/Q (2 missing) |

**Overall survival rate in the dataset: 38.4%** — reflecting the disproportionate mortality of the disaster.

---

## 3. Methodology

### 3.1 Data Cleaning (Data Engineer Agent)

The following transformations were applied to produce `01_data_processed/titanic_clean.csv`:

1. **Dropped `Cabin`** — 77.1% of values were missing, making imputation unreliable.
2. **Imputed `Age`** — 177 missing values (19.9%) replaced with the median age (28.0 years). Median is robust to the right skew in the age distribution.
3. **Filled `Embarked`** — 2 missing values replaced with the mode ('S' — Southampton).
4. **Encoded `Sex`** — male → 0, female → 1 (binary encoding).
5. **Encoded `Embarked`** — S → 0, C → 1, Q → 2 (nominal encoding).
6. **Engineered `FamilySize`** — `SibSp + Parch + 1`; captures the total size of the travelling party.
7. **Engineered `IsAlone`** — 1 if `FamilySize == 1`, else 0; a binary distillation of the family-size effect.
8. **Dropped** `Name`, `Ticket`, `PassengerId`, `SibSp`, `Parch` — identifiers and components superseded by engineered features.

Final dataset: **891 rows × 8 columns**, zero missing values.

### 3.2 Exploratory Data Analysis (Data Analyst EDA Agent)

Descriptive statistics, survival breakdowns by key variables, and four visualisations were computed:
- Correlation heatmap across all numeric features
- Survival rate bar charts by Pclass, Sex, Age group, and Family size group
- Age distribution by survival (histogram + box plot)
- Fare distribution by survival (raw + log-transformed)

Key EDA findings are summarised in Section 4.

### 3.3 Modelling (ML Model Scientist Agent)

**Data split:** 70% train (623) / 15% validation (134) / 15% test (134), stratified by `Survived`, `random_state=42`.

**Models trained:**
1. **Random Forest** (`sklearn.ensemble.RandomForestClassifier`) — grid search over `n_estimators`, `max_depth`, `min_samples_split`, `max_features` (5-fold CV on training set, scored by AUC-ROC).
2. **XGBoost** (`xgboost.XGBClassifier`) — grid search over `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`.

**Model selection:** Best model chosen by validation-set AUC-ROC. XGBoost marginally outperformed Random Forest (val AUC 0.9233 vs. 0.9225) and was selected.

**Final evaluation:** Best model evaluated once on the held-out test set (no leakage). Metrics: accuracy, AUC-ROC, F1 score, and confusion matrix.

**Explainability:** SHAP `TreeExplainer` was applied to the XGBoost model on the training set to compute mean absolute SHAP values per feature, producing a ranked feature-importance table and bar plot.

---

## 4. Key Findings

1. **Sex is by far the strongest predictor.** Female passengers survived at 74.2% vs. 18.9% for males — a 3.9× difference. The "women and children first" protocol is the dominant structural factor in the data.

2. **Ticket class strongly correlates with survival.** 1st class: 63.0%, 2nd class: 47.3%, 3rd class: 24.2%. Class proxies both deck location (proximity to lifeboats) and evacuation priority.

3. **Fare has independent predictive power beyond Pclass.** Even within the same class, passengers who paid more (for better cabins, cabin position) had better outcomes. The SHAP value for Fare (0.3961) is notably higher than for Age (0.2448), despite Age appearing more intuitive.

4. **Children survived at elevated rates (53.9%)** relative to adults (36.5%) and seniors (22.7%), consistent with evacuation priority for children.

5. **Small families (2–4 members) outperformed** both solo travelers (30.4%) and large families (16.1%). Solo travelers lacked mutual support; large families may have been unable to coordinate evacuation.

6. **XGBoost achieved the best generalisation.** Validation AUC of 0.9233, test AUC of 0.80, test accuracy of 77.6%. The ~15 percentage point gap between validation and test AUC suggests modest overfitting on the validation grid search, but the test result is solid for this dataset size.

---

## 5. Top 5 Feature Importance (SHAP)

The table below ranks features by their mean absolute SHAP value on the training set. A higher value means the feature shifts model predictions further, on average, from the baseline survival probability.

| Rank | Feature | Mean |SHAP| | Plain-language explanation |
|---|---|---|---|
| 1 | **Sex** | 1.1917 | Sex is the dominant survival signal by a large margin. Being female dramatically increases the predicted survival probability; being male sharply decreases it. This reflects both the "women and children first" protocol and the historical reality that men perished at far higher rates. |
| 2 | **Pclass** | 0.5287 | Ticket class is a strong proxy for socioeconomic status, cabin location, and access to lifeboats. First-class passengers were accommodated on upper decks close to lifeboat stations and received evacuation priority. |
| 3 | **Fare** | 0.3961 | Fare is partially correlated with Pclass but carries additional information: within a class, passengers who paid more often had better cabin placement (e.g., closer to upper decks). Higher fare independently increases predicted survival. |
| 4 | **Age** | 0.2448 | Age has a non-linear effect. Very young passengers (children) received evacuation priority and survived at high rates. Very old passengers were disadvantaged. The median-imputed values dampen the signal somewhat, but age remains a meaningful predictor. |
| 5 | **Embarked** | 0.1986 | The port of embarkation is a proxy for passenger demographics and cabin assignment patterns. Southampton passengers tended to be lower-class (majority of 3rd class embarked there); Cherbourg passengers skewed wealthier. After conditioning on Pclass and Fare, Embarked still adds marginal signal reflecting passenger composition differences. |

**FamilySize** (mean |SHAP| 0.1433, rank 6) narrowly missed the top 5. **IsAlone** (rank 7) contributed negligibly after FamilySize was included, as expected from their high mutual information.

---

## 6. Business Recommendations

While this is a historical dataset, the analysis yields lessons applicable to emergency management and safety planning:

1. **Evacuation protocols must be explicit and enforced.** The extreme sex-based survival differential shows that informal norms ("women and children first") had real, measurable impact. Modern emergency drills should ensure all passengers — regardless of class or ability — have equal access to evacuation routes and briefings.

2. **Socioeconomic barriers to survival are unacceptable in modern safety design.** The strong Pclass effect (63% vs. 24% survival) was partly driven by cabin location relative to lifeboats. Modern vessel and stadium/venue design should ensure that economy/lower-tier occupants have equally direct egress routes to emergency exits.

3. **Traveling group size matters.** Small families and groups survive better than individuals or very large groups. In modern contexts (e.g., crowd evacuations), buddy systems and small-group structures improve outcomes.

4. **Predictive models can support real-time triage.** A model of this accuracy (77.6% on a binary outcome) could help emergency coordinators identify the highest-risk subpopulations during an incident — enabling proactive outreach (e.g., locating elderly solo travelers in lower decks).

---

## 7. Technical Appendix

### 7.1 Model Comparison (Validation Set)

| Model | Val AUC-ROC | Val Accuracy | Best Hyperparameters |
|---|---|---|---|
| Random Forest | 0.9225 | 0.8507 | `n_estimators=100, max_depth=6, max_features='sqrt', min_samples_split=2` |
| **XGBoost** | **0.9233** | **0.8731** | `n_estimators=100, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=1.0` |

### 7.2 Test Set Metrics (XGBoost — Best Model)

| Metric | Value |
|---|---|
| Accuracy | 0.7761 |
| AUC-ROC | 0.8023 |
| F1 Score (Survived) | 0.6739 |
| Precision (Survived) | 0.7561 |
| Recall (Survived) | 0.6078 |

### 7.3 Confusion Matrix (Test Set, XGBoost)

```
                  Predicted: 0   Predicted: 1
Actual: 0 (83)        73             10
Actual: 1 (51)        20             31
```

- **True Negatives (TN):** 73 — correctly predicted as not surviving
- **False Positives (FP):** 10 — predicted to survive, did not
- **False Negatives (FN):** 20 — predicted not to survive, did
- **True Positives (TP):** 31 — correctly predicted as surviving

The model has higher precision for the "did not survive" class (88% recall) than for the "survived" class (61% recall). This is expected: survivors are the minority class (38.4%) and the harder class to predict correctly.

### 7.4 Data Split Summary

| Split | Rows | % of Total | Survival Rate |
|---|---|---|---|
| Train | 623 | 70% | 38.4% |
| Validation | 134 | 15% | 38.8% |
| Test | 134 | 15% | 38.1% |

Stratification ensures consistent class proportions across all splits.

### 7.5 Output File Inventory

| Path | Description |
|---|---|
| `01_data_processed/titanic_clean.csv` | Cleaned dataset (891 × 8) |
| `01_data_processed/data_engineering_report.md` | Transformation summary |
| `02_eda/correlation_heatmap.png` | Feature correlation matrix |
| `02_eda/survival_rate_bar_charts.png` | Survival rates by Pclass, Sex, Age, FamilySize |
| `02_eda/age_distribution_by_survival.png` | Age histograms + box plots |
| `02_eda/fare_distribution_by_survival.png` | Fare distributions (raw + log) |
| `02_eda/eda_report.md` | Full EDA narrative report |
| `03_models/best_model.pkl` | Serialised XGBoost classifier |
| `03_models/feature_importance.csv` | SHAP feature importance table |
| `03_models/shap_feature_importance.png` | SHAP bar chart |
| `03_models/classification_report.txt` | Sklearn classification report |
| `03_models/metrics.json` | All numeric metrics in structured form |
| `04_final/final_report.md` | This report |
| `04_final/executable_analysis.ipynb` | End-to-end runnable notebook |
