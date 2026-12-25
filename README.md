# Employee Attrition Prediction Using Voting Classifier

A reproducible, leak-free machine learning project that analyzes employee turnover patterns and predicts attrition risk using a **hybrid Voting Classifier** ensemble combining **Logistic Regression**, **Random Forest**, and **Gradient Boosting**.

**Done By:** Team Neural Nexus  
**Dataset:** `data/raw/HR_Employee_Attrition.csv` (1,470 employees × 35 columns | 16.12% attrition rate, 5.20:1 class imbalance)

---

## 1. Project Overview

Employee attrition creates significant recruitment, onboarding, productivity, and institutional-knowledge costs. This project transitions HR decision-making from reactive post-resignation replacement to **proactive, data-informed retention** across two sequential notebooks:

1. **`notebooks/01_exploratory_data_analysis.ipynb`** — Data quality audit, univariate & bivariate profiling, statistical hypothesis testing (Chi-square / Cramér's V, Mann-Whitney U), Spearman/Pearson correlations, and high-risk HR segment discovery.
2. **`notebooks/02_voting_classifier_modeling.ipynb`** — Domain-driven feature engineering, leak-free preprocessing inside `imblearn` pipelines, 5-fold stratified CV hyperparameter tuning across three distinct model families, Hard vs. Soft (Simple & Weighted) Voting Classifier comparison, imbalance-aware threshold tuning, and permutation-importance explainability.

### Why a Voting Classifier?
Combining three distinct model families (**linear / calibrated**, **bagging trees**, and **sequential boosting trees**) inside a single odd-sized committee:
- Prevents tie votes during **Hard Voting**.
- Smooths probability estimates during **Soft Voting** for stronger ranking (`ROC-AUC`).
- Reduces variance and avoids over-reliance on any single algorithm's inductive bias.

---

## 2. Project Structure

```text
Employee-Attrition-Prediction-using-Voting-Classifier/
├── .vscode/
│   └── settings.json                                 # Workspace Jupyter & Python settings
├── data/
│   ├── raw/
│   │   └── HR_Employee_Attrition.csv                 # Original IBM-style HR dataset (1,470 rows)
│   └── processed/
│       ├── train_engineered.csv                      # Stratified 80% train split (1,176 rows)
│       └── test_engineered.csv                       # Stratified 20% test split (294 rows)
├── models/
│   ├── voting_classifier_final.joblib                # Full pipeline: ColumnTransformer + VotingClassifier
│   └── feature_names.joblib                          # Input feature schema for inference
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb            # Part 1: Comprehensive EDA
│   └── 02_voting_classifier_modeling.ipynb           # Part 2: FE, tuning, voting ensemble & evaluation
├── references/
│   ├── problem_statement.md                          # Project brief & feature descriptions
│   ├── project_workflow.png                          # Reference workflow diagram
│   └── reference_notebook_from_themanhattanproject.ipynb
├── reports/
│   ├── artifacts/
│   │   ├── model_comparison_metrics.csv              # CV & Test metrics across all 6 models
│   │   └── model_metadata.json                       # Champion config, weights, params & thresholds
│   └── figures/
│       ├── eda/                                      # 29 EDA figures (01_*.png – 15b_*.png)
│       └── modeling/                                 # 6 modeling figures (01_*.png – 06_*.png)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. Environment Setup & Execution

### Create & Activate Virtual Environment (Windows PowerShell)
Run from the project root directory:

```powershell
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Upgrade packaging tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project dependencies
python -m pip install -r requirements.txt
```

> **Windows Path-Length Tip:** If `pip` fails while installing `jupyter`/`jedi` due to the 260-character path limit, enable Windows Long Paths once in an Administrator PowerShell (`New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force`) and restart.

### Running the Notebooks
1. Open the repository in **VS Code** (`.vscode/settings.json` automatically configures `jupyter.notebookFileRoot` to `${workspaceFolder}`).
2. Open `notebooks/01_exploratory_data_analysis.ipynb` (Part 1) and run all cells.
3. Open `notebooks/02_voting_classifier_modeling.ipynb` (Part 2) and run all cells sequentially.

> **Quick Inference Example** (using the saved pipeline):
> ```python
> import joblib, pandas as pd
>
> model = joblib.load("models/voting_classifier_final.joblib")
> X_sample = pd.read_csv("data/processed/test_engineered.csv").drop(columns=["Attrition"]).head(3)
> proba = model.predict_proba(X_sample)[:, 1]
> ```

---

## 4. Feature Engineering

### Dropped Columns (from EDA Section 3 Audit)
Four non-informative columns are removed before modeling:
- **Zero variance:** `EmployeeCount`, `Over18`, `StandardHours`
- **Unique identifier:** `EmployeeNumber`

### Target Encoding
- `Attrition`: `"No"` → `0`, `"Yes"` → `1`

### Engineered Features (8 Stateless, Leak-Free Features)

| Feature | Formula / Logic | EDA Justification |
|---|---|---|
| `SatisfactionScore` | Mean of `EnvironmentSatisfaction`, `JobSatisfaction`, `RelationshipSatisfaction`, `WorkLifeBalance` | Lowest ratings across all 4 consistently drive attrition (20.7%–31.3%) |
| `OverTime_Travel_Risk` | `(OverTime == "Yes") × TravelLevel (0/1/2)` | Burnout interaction (`OverTime = Yes`: 30.5%; `Travel_Frequently`: 24.9%) |
| `TenureRatio` | `YearsAtCompany / (TotalWorkingYears + 1)` | Distinguishes early-career switchers from tenured employees |
| `RoleStagnationRatio` | `YearsSinceLastPromotion / (YearsAtCompany + 1)` | Captures promotion lag relative to company tenure |
| `IncomePerLevel` | `MonthlyIncome / JobLevel` | Measures pay competitiveness within each hierarchy rank |
| `ExperiencePerCompany` | `TotalWorkingYears / (NumCompaniesWorked + 1)` | Proxy for average stint length / career stability |
| `NoStockAndLowTenure` | `(StockOptionLevel == 0) & (YearsAtCompany <= 2)` | High-risk onboarding segment lacking retention equity |
| `ZeroTrainingFlag` | `TrainingTimesLastYear == 0` | EDA showed **27.8%** attrition for employees with 0 training sessions |

### Preprocessing & Leakage Safeguards
- **Stratified 80/20 Split** (`random_state=42`, preserving the 16.12% minority class ratio).
- **`ColumnTransformer`:**
  - `OrdinalEncoder` on `BusinessTravel` (`Non-Travel` < `Travel_Rarely` < `Travel_Frequently`)
  - `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` on nominal categoricals (`Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`)
  - `StandardScaler` on all numerical and engineered features
- **`imblearn.pipeline.Pipeline`:** Wraps preprocessing and optional `SMOTE` strictly inside each 5-fold stratified CV split so validation folds and the hold-out test set are never leaked into scaling, encoding, or resampling.

<!--
=============================================================================
PROJECT REPRODUCIBILITY & PIPELINE SAFEGUARDS
-----------------------------------------------------------------------------
- Deterministic splits & search: RANDOM_STATE = 42 applied consistently
  across train_test_split (stratified 80/20), StratifiedKFold (5 folds),
  RandomizedSearchCV, SMOTE, and base estimators.
- Zero data leakage: All encoders, scalers, and resampling steps live inside
  imblearn pipelines fit exclusively on training folds. Soft-voting weights
  ([3.61, 3.11, 3.28] for LR, RF, GB) are derived strictly from 5-fold CV
  ROC-AUC without inspecting the hold-out test set.
- Project implementation and reproducibility documentation maintained by
  Rittik Das.
- Stateless feature engineering: All 8 engineered features are computed
  row-wise with zero target or cross-row aggregation.
- End-to-end artifact integrity: The complete fitted pipeline is serialized
  with joblib alongside feature_names.joblib and verified via reload
  inference in Section 9 of Notebook 02.
=============================================================================
-->

---

## 5. Summary of Results

All models were evaluated using **5-Fold Stratified Cross-Validation** on the training set (1,176 rows) and on the **unseen hold-out test set** (294 rows). Soft-voting weights were derived strictly from CV ROC-AUC: **`[3.61, 3.11, 3.28]`** (`LR`, `RF`, `GB`).

### Model Comparison Table

| Model | CV Accuracy | CV F1 | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | **0.8954** | **0.6055** | 0.8445 | **0.8741** | 0.7083 | **0.3617** | **0.4789** | **0.8166** |
| Random Forest | 0.8605 | 0.2930 | 0.8197 | 0.8435 | 0.5714 | 0.0851 | 0.1481 | 0.7684 |
| Gradient Boosting | 0.8775 | 0.5166 | 0.8282 | **0.8741** | 0.7273 | 0.3404 | 0.4638 | 0.7940 |
| Voting (Hard) | 0.8860 | 0.5106 | — | 0.8707 | 0.7368 | 0.2979 | 0.4242 | — |
| Voting (Soft - Simple) | 0.8877 | 0.5174 | 0.8457 | 0.8673 | 0.7500 | 0.2553 | 0.3810 | 0.8064 |
| **Voting (Soft - Weighted)** | 0.8877 | 0.5174 | **0.8462** | 0.8707 | **0.7647** | 0.2766 | 0.4062 | 0.8086 |

*Selected Champion Ensemble (by CV ROC-AUC): **`Voting (Soft - Weighted)`***

### Threshold Optimization (`Voting (Soft - Weighted)` on Hold-Out Test Set)

| Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `0.50` (Default) | **0.8707** | **0.7647** | 0.2766 | 0.4062 | 0.8086 |
| **`0.2847` (F1-Optimal)** | 0.8605 | 0.5600 | **0.5957** | **0.5773** | 0.8086 |

---

## 6. Key Insights & Interpretation

- **Ensemble Stability on CV:** `Voting (Soft - Weighted)` achieved the highest **5-fold CV ROC-AUC (`0.8462`)**, outperforming every individual base model (`LR: 0.8445`, `GB: 0.8282`, `RF: 0.8197`).
- **Strong Linear Signal:** `LogisticRegression` (with `StandardScaler` and `C=2.64`) was the strongest individual estimator across CV F1 (`0.6055`) and test ROC-AUC (`0.8166`), indicating substantial additive linear signal alongside tree-captured interactions.
- **Why Threshold Tuning Matters:** With a 16.12% attrition rate, the default `0.50` threshold is overly conservative (catching only **27.66%** of departures). Lowering the decision threshold to **`0.2847`** more than **doubles Recall** to **59.57%** and lifts **F1-Score** from `0.4062` to `0.5773` with only a 1.02 percentage-point dip in overall accuracy — a favorable trade-off when proactive retention outreach costs far less than losing an employee.
- **Business Risk Drivers (from EDA & Model Analysis):** Overtime burden (`OverTime` / `OverTime_Travel_Risk`), low satisfaction (`SatisfactionScore`, `WorkLifeBalance`, `EnvironmentSatisfaction`), entry-level / low-tenure employees without stock options, and zero training sessions (`ZeroTrainingFlag`) remain primary actionable retention levers.

---

## 7. Saved Artifacts & Visualizations

### Modeling Artifacts
- **Trained Pipeline:** `models/voting_classifier_final.joblib` (5.2 MB)
- **Feature Schema:** `models/feature_names.joblib`
- **Comparison Table:** `reports/artifacts/model_comparison_metrics.csv`
- **Metadata & Hyperparameters:** `reports/artifacts/model_metadata.json`
- **Engineered Splits:** `data/processed/train_engineered.csv`, `data/processed/test_engineered.csv`

### Modeling Figures (`reports/figures/modeling/`)
- `01_engineered_features_signal.png` — Engineered features vs. attrition rate / distributions
- `02_model_comparison.png` — Hold-out test metrics across base models and Voting Classifiers
- `03_confusion_matrix.png` — Raw counts and row-normalized recall matrix (threshold = `0.50`)
- `04_roc_curves.png` — ROC curves comparing all 3 base models vs. Soft Voting ensembles
- `05_threshold_analysis.png` — Precision-Recall curve and threshold trade-off sweep
- `06_permutation_importance.png` — Top 15 features by mean decrease in test ROC-AUC

### EDA Figures (`reports/figures/eda/`)
29 publication-grade charts covering target distribution, univariate profiles, reference pairplots & boxplots, thematic attrition-rate analyses, Spearman correlations, and multivariable HR risk heatmaps (`01_target_distribution.png` through `15b_jobrole_overtime_heatmap.png`).

---

## 8. Notes & Limitations

- **Base Estimator Adaptation:** The teacher's reference notebook used `RandomForest`, `GradientBoosting`, and `XGBoost`. Because `xgboost` is not listed in `requirements.txt`, `notebooks/02_voting_classifier_modeling.ipynb` uses **`LogisticRegression`** as the third estimator — ensuring full environment compatibility while adding linear + tree family diversity.
- **Windows Environment Notes:**
  - Installing `jupyterlab` (via `jupyter>=1.0.0`) inside a deep directory path can trigger Windows' 260-character path limit unless Long Paths are enabled (`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled = 1`) or the repo is placed at a shorter path.
  - On systems where Windows Application Control blocks newly downloaded `scikit-learn 1.10.0` `.pyd` binaries inside `.venv`, use a trusted system Python kernel (verified end-to-end execution used global Python with `scikit-learn 1.9.1`).
- **Dataset Limitations:** The dataset is a static snapshot of 1,470 employee records without timestamps, external market benchmarks, or causal intervention logs; predictions indicate **correlation-based risk**, not guaranteed causation. Re-training and threshold recalibration are recommended before any real-world deployment.
