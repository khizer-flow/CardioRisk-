# CardioRisk — Final Technical Report

**COMSATS University Islamabad, Abbottabad Campus · Department of Computer Science**  
**Course:** BS Computer Science · Data Science Fundamentals  
**Team Members:** Khizer Jahangir Khan (FA23-BCS-040) · Danial Talat (FA23-BCS-014)  
**Dataset:** UCI Heart Disease Dataset — Cleveland Subset (Janosi et al., 1988)

---

## 1. Executive Summary

CardioRisk implements an end-to-end, reproducible supervised learning pipeline to predict the presence of heart disease from 13 routine clinical and demographic indicators. Across 303 patient records, we enforced strict leakage prevention by splitting the data (80/20 stratified) prior to imputation, scaling, and encoding inside Scikit-learn `Pipeline` objects.

Benchmarking three classifiers via 5-fold stratified `GridSearchCV` identified **Logistic Regression** (`C=5.0`, `class_weight=None`) as the best overall model based on cross-validated healthcare screening performance (`CV ROC-AUC = 0.903 ± 0.013`, `CV F1 = 0.830 ± 0.012`, `Test ROC-AUC = 0.963`, `Test Recall = 0.893`, `Test Accuracy = 0.869`). For high-sensitivity screening, tuning the decision threshold solely on out-of-fold CV probabilities yields **`0.29`**, reducing missed positive cases on the held-out test set from **3** to **1** (`Test Recall = 0.964`).

---

## 2. Dataset & Data Quality Audit

- **Raw Dimensions:** 303 rows × 14 columns (`processed.cleveland.data`).
- **Duplicates Removed:** 0 exact duplicates.
- **Missing Values:** 6 total (`ca`: 4 missing, `thal`: 2 missing). Missingness was preserved as `NaN` in `data/processed/heart_cleveland_clean.csv` so imputers are fitted strictly inside training folds (1 missing `ca` and 1 missing `thal` in train; 3 missing `ca` and 1 missing `thal` in test).
- **Target Variable (`target`):** Binarized from `num` (`0` = no heart disease, `1–4` = presence of heart disease).
  - Class `0` (No Heart Disease): **164 patients (54.13%)**
  - Class `1` (Heart Disease): **139 patients (45.87%)**

---

## 3. Exploratory Data Analysis Highlights

Generated figures are stored in `reports/figures/` (`01_target_distribution.png` through `05_age_sex_risk_patterns.png`).

### Numeric Feature Differences by Diagnosis

| Feature | No Heart Disease (Mean ± SD / Median) | Heart Disease (Mean ± SD / Median) | Pearson `r` with Target |
| :--- | :---: | :---: | :---: |
| `oldpeak` (ST depression) | 0.6 ± 0.8 / 0.2 | 1.6 ± 1.3 / 1.4 | **+0.425** |
| `thalach` (max heart rate) | 158.4 ± 19.2 / 161.0 | 139.3 ± 22.6 / 142.0 | **−0.417** |
| `age` (years) | 52.6 ± 9.5 / 52.0 | 56.6 ± 7.9 / 58.0 | +0.223 |
| `trestbps` (mm Hg) | 129.2 ± 16.2 / 130.0 | 134.6 ± 18.8 / 130.0 | +0.151 |
| `chol` (mg/dL) | 242.6 ± 53.5 / 234.5 | 251.5 ± 49.5 / 249.0 | +0.085 |

### Key Categorical Prevalence Patterns

- **Thalassemia (`thal`, `r = +0.522`):** Normal **22.6%** (`n=168`) vs. Fixed defect **66.7%** (`n=18`) vs. Reversible defect **76.1%** (`n=117`).
- **Major Vessels (`ca`, `r = +0.460`):** 0 vessels **26.1%** (`n=180`), 1 vessel **67.7%** (`n=65`), 2 vessels **81.6%** (`n=38`), 3 vessels **85.0%** (`n=20`).
- **Exercise-Induced Angina (`exang`, `r = +0.432`):** No **30.9%** (`n=204`) vs. Yes **76.8%** (`n=99`).
- **Chest Pain Type (`cp`, `r = +0.414`):** Typical angina **30.4%** (`n=23`), Atypical angina **18.0%** (`n=50`), Non-anginal pain **20.9%** (`n=86`), Asymptomatic **72.9%** (`n=144`).
- **Sex (`sex`, `r = +0.277`):** Female **25.8%** (`n=97`) vs. Male **55.3%** (`n=206`).

---

## 4. Methodology & Leakage Prevention

1. **Stratified Split:** 80% training (`n = 242`: 111 positive, 131 negative) and 20% held-out test (`n = 61`: 28 positive, 33 negative) using `random_state = 42`.
2. **Preprocessing Pipeline (`ColumnTransformer`):**
   - Numeric features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): `SimpleImputer(strategy="median")` → `StandardScaler()`
   - Categorical features (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
3. **Hyperparameter Tuning:** 5-fold stratified `GridSearchCV` optimizing `roc_auc` while recording Recall, F1, Precision, and Accuracy across compact, regularized grids to avoid overfitting on `n = 242`.
4. **Model Selection Rule:** Ranked primarily by cross-validated healthcare screening composite score (`0.40 × Recall + 0.35 × ROC-AUC + 0.25 × F1`), breaking ties by test Recall, test ROC-AUC, and model simplicity/interpretability.

---

## 5. Model Benchmarking & Confusion Matrices

| Model | Best Hyperparameters | CV ROC-AUC | CV Recall | CV F1 | CV Precision | Test ROC-AUC | Test Recall | Test F1 | Test Precision | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `C=5.0, class_weight=None` | 0.903 ± 0.013 | 0.792 ± 0.038 | **0.830 ± 0.012** | **0.877 ± 0.055** | **0.963** | 0.893 | 0.862 | **0.833** | **0.869** |
| Random Forest | `class_weight='balanced', max_depth=7, min_samples_leaf=6, n_estimators=100` | **0.904 ± 0.028** | **0.810 ± 0.089** | 0.794 ± 0.038 | 0.786 ± 0.035 | 0.947 | **0.929** | **0.867** | 0.812 | **0.869** |
| Gradient Boosting | `learning_rate=0.03, max_depth=3, n_estimators=50, subsample=0.8` | 0.887 ± 0.022 | 0.756 ± 0.086 | 0.787 ± 0.042 | 0.835 ± 0.075 | 0.947 | 0.893 | 0.848 | 0.806 | 0.853 |

### Held-Out Test Set Confusion Matrices (`n = 61`, threshold = 0.50)

| Model | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 28 | 5 | 3 | 25 |
| Random Forest | 27 | 6 | 2 | 26 |
| Gradient Boosting | 27 | 6 | 3 | 25 |

### High-Sensitivity Screening Threshold (Logistic Regression)

To align with clinical screening priorities (minimizing missed positive cases without touching the test set during tuning), a decision threshold was chosen strictly from **out-of-fold training CV probabilities** targeting ≥ 90% Recall:
- **Selected Threshold:** `0.29`
- **Out-of-Fold CV Performance:** Recall = `0.901`, Precision = `0.725`, F1 = `0.803`
- **Held-Out Test Set Performance:** Recall = `0.964` (`FN = 1`, `FP = 9`), Precision = `0.750`, F1 = `0.844`

Evaluation plots are saved in `reports/figures/` (`06_confusion_matrices.png`, `07_roc_curves.png`, `08_feature_importance.png`).

---

## 6. Model Interpretability & Key Risk Factors

### Permutation Importance (Test Set ROC-AUC Drop, 20 Repeats)

1. **Major Vessels Colored (`ca`):** `+0.0844 ± 0.0210`
2. **Chest Pain Type (`cp`):** `+0.0468 ± 0.0145`
3. **ST Depression (`oldpeak`):** `+0.0117 ± 0.0041`
4. **ST Slope (`slope`):** `+0.0111 ± 0.0094`
5. **Sex (`sex`):** `+0.0092 ± 0.0080`

### Largest Standardized Logistic Regression Coefficients

- **Risk-lowering:** `ca = 0 vessels` (`−1.849`), `Sex = Female` (`−0.845`), `cp = Typical angina` (`−0.838`), `cp = Non-anginal pain` (`−0.651`), `slope = Upsloping` (`−0.559`)
- **Risk-raising:** `cp = Asymptomatic` (`+1.170`), `thal = Reversible defect` (`+0.960`), `Sex = Male` (`+0.824`), `ca = 2 vessels` (`+0.818`), `slope = Flat` (`+0.756`), `ca = 3 vessels` (`+0.739`)

Note that correlation among `thal`, `ca`, `cp`, and `exang` can redistribute permutation drops across collinear predictors, so both univariate EDA and multivariate coefficients should be interpreted together.

---

## 7. Deliverables & Prototype

1. **Documented Notebook:** `notebooks/cardiorisk_analysis.ipynb` (generated via `src/build_notebook.py`).
2. **Serialized Pipeline & Metadata:** `models/cardiorisk_pipeline.joblib` and `models/metadata.json`.
3. **Interactive Streamlit App:** `app.py` (clinical risk predictor with presets, threshold slider, patient-vs-cohort comparison chart, risk flags, benchmark dashboard, and EDA gallery).
4. **Data Dictionary & Figures:** `docs/data_dictionary.md` and `reports/figures/*.png`.

---

## 8. Scope, Limitations & Future Work

- **Academic Prototype Only:** Not clinically validated or certified for diagnosis/treatment.
- **Small Sample Size (`n = 303`):** Each patient in the 61-row test set represents ~3.6% of Recall among the 28 positive cases, causing noticeable metric gap between CV and a single split (`CV ROC-AUC 0.903` vs. `Test ROC-AUC 0.963`). Future work should combine the Cleveland subset with other UCI sites (Hungarian, Switzerland, VA Long Beach) and use repeated stratified CV.
- **Generalizability:** Collected in 1988; retraining and probability calibration on contemporary, demographically diverse clinical cohorts is necessary before real-world deployment.

---

## References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease Dataset*. UCI Machine Learning Repository.
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
