# CardioRisk Data Dictionary

**Source:** UCI Machine Learning Repository — Heart Disease Dataset (Cleveland subset, `processed.cleveland.data`), Janosi et al. (1988).  
**Dimensions:** 303 patient records × 14 original attributes (13 predictors + 1 target binarized from `num`).

| Column | Role | Type | Unit / Encoded Values | Missing (Raw) | Clinical Description |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `age` | Predictor | Numeric (`float64`) | Years (29–77) | 0 | Age of the patient in years. |
| `sex` | Predictor | Categorical (`float64`) | `0` = Female, `1` = Male | 0 | Biological sex recorded in the study. |
| `cp` | Predictor | Categorical (`float64`) | `1` = Typical angina, `2` = Atypical angina, `3` = Non-anginal pain, `4` = Asymptomatic | 0 | Chest pain type experienced by the patient. |
| `trestbps` | Predictor | Numeric (`float64`) | mm Hg (94–200) | 0 | Resting blood pressure on admission to hospital. |
| `chol` | Predictor | Numeric (`float64`) | mg/dL (126–564) | 0 | Serum cholesterol level. |
| `fbs` | Predictor | Categorical (`float64`) | `0` = False (≤ 120 mg/dL), `1` = True (> 120 mg/dL) | 0 | Whether fasting blood sugar exceeds 120 mg/dL. |
| `restecg` | Predictor | Categorical (`float64`) | `0` = Normal, `1` = ST-T wave abnormality, `2` = Probable/definite left ventricular hypertrophy | 0 | Resting electrocardiographic results. |
| `thalach` | Predictor | Numeric (`float64`) | bpm (71–202) | 0 | Maximum heart rate achieved during exercise testing. |
| `exang` | Predictor | Categorical (`float64`) | `0` = No, `1` = Yes | 0 | Exercise-induced angina indicator. |
| `oldpeak` | Predictor | Numeric (`float64`) | ST units (0.0–6.2) | 0 | ST depression induced by exercise relative to rest. |
| `slope` | Predictor | Categorical (`float64`) | `1` = Upsloping, `2` = Flat, `3` = Downsloping | 0 | Slope of the peak exercise ST segment. |
| `ca` | Predictor | Categorical (`float64`) | `0`, `1`, `2`, `3` major vessels | **4** (`?`) | Number of major vessels colored by fluoroscopy. |
| `thal` | Predictor | Categorical (`float64`) | `3` = Normal, `6` = Fixed defect, `7` = Reversible defect | **2** (`?`) | Thalassemia stress test defect status. |
| `num` → `target` | Target | Binary (`int64`) | Raw `0` → `0` (No heart disease); Raw `1–4` → `1` (Presence of heart disease) | 0 | Angiographic heart disease diagnosis (>50% diameter narrowing in any major vessel). |

## Missing-Value Handling Strategy

- **`data/processed/heart_cleveland_clean.csv`** retains `NaN` values in `ca` (4 rows) and `thal` (2 rows) so that missing-value imputation occurs strictly inside Scikit-learn `Pipeline` training folds during cross-validation, preventing data leakage.
- **`data/processed/heart_cleveland_eda.csv`** is a separate mode-imputed copy used only for exploratory visualization and summary statistics.

## Reference

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease Dataset*. UCI Machine Learning Repository.
