# CardioRisk: Heart Disease Risk Prediction Framework

An end-to-end, reproducible, **leakage-free** supervised learning pipeline and interactive Streamlit screening prototype trained on the **UCI Cleveland Heart Disease Dataset** (Janosi et al., 1988).

- **Institution:** COMSATS University Islamabad, Abbottabad Campus — Department of Computer Science
- **Course:** BS Computer Science · Data Science Fundamentals (Semester Project)
- **Team:** Khizer Jahangir Khan (`FA23-BCS-040`) · Danial Talat (`FA23-BCS-014`)

> **Educational Scope Disclaimer:** CardioRisk is an academic decision-support prototype and is **not** a certified medical diagnostic tool. It must not be used for real clinical decisions.

---

## Key Results Summary

All preprocessing (median/mode imputation, standardization, and one-hot encoding) is performed inside Scikit-learn `Pipeline` / `ColumnTransformer` objects fitted strictly inside training folds (80/20 stratified split, 5-fold stratified CV).

| Model | CV ROC-AUC (mean ± std) | CV Recall | CV F1 | Test ROC-AUC (n=61) | Test Recall | Test F1 | Test Precision | Test Accuracy | FN / FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** ⭐ | **0.903 ± 0.013** | 0.792 ± 0.038 | **0.830 ± 0.012** | **0.963** | 0.893 | 0.862 | **0.833** | **0.869** | 3 / 5 |
| Random Forest | 0.904 ± 0.028 | **0.810 ± 0.089** | 0.794 ± 0.038 | 0.947 | **0.929** | **0.867** | 0.812 | **0.869** | **2** / 6 |
| Gradient Boosting | 0.887 ± 0.022 | 0.756 ± 0.086 | 0.787 ± 0.042 | 0.947 | 0.893 | 0.848 | 0.806 | 0.853 | 3 / 6 |

- **Selected Production Model:** **Logistic Regression** (`C=5.0`, `class_weight=None`) — highest composite 5-fold CV healthcare score (`0.40 × Recall + 0.35 × ROC-AUC + 0.25 × F1`), lowest variance across folds, strong test ROC-AUC (`0.963`), and full linear interpretability.
- **High-Sensitivity Screening Threshold:** Out-of-fold CV analysis identifies threshold **`0.29`** to achieve ≥90% Recall (`OOF Recall = 0.901`, `OOF Precision = 0.725`; on held-out test set: `Recall = 0.964`, `FN = 1`, `FP = 9`).
- **Top Permutation Drivers:** Major vessels (`ca`), chest pain type (`cp`), ST depression (`oldpeak`), ST slope (`slope`), and `sex`.

---

## Project Structure

```text
.
├── app.py                              # Interactive Streamlit screening dashboard
├── requirements.txt                    # Python package dependencies
├── README.md                           # Project documentation & quickstart
├── data/
│   ├── raw/processed.cleveland.data    # Raw UCI Cleveland dataset (303 x 14)
│   └── processed/
│       ├── heart_cleveland_clean.csv   # Clean dataset (NaNs preserved for CV imputation)
│       └── heart_cleveland_eda.csv     # Mode-imputed copy used only for EDA visuals
├── docs/
│   └── data_dictionary.md              # Full 14-attribute clinical data dictionary
├── models/
│   ├── cardiorisk_pipeline.joblib      # Serialized best Scikit-learn pipeline
│   └── metadata.json                   # CV/test metrics, importances, cohort stats
├── notebooks/
│   └── cardiorisk_analysis.ipynb       # Self-contained end-to-end analysis notebook
├── reports/
│   ├── model_comparison.csv            # Benchmark summary table
│   ├── technical_report.md             # Concise final technical report
│   └── figures/                        # 8 generated EDA & evaluation PNG figures
└── src/
    ├── __init__.py
    ├── config.py                       # Shared paths, schema, and clinical labels
    ├── data_prep.py                    # Ingestion, validation, cleaning
    ├── eda.py                          # Summary stats & 5 EDA figures
    ├── train.py                        # Leakage-free training, CV, plots & export
    └── build_notebook.py               # Generator for notebooks/cardiorisk_analysis.ipynb
```

---

## How to Reproduce

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Prepare the dataset** (if re-running from `data/raw/processed.cleveland.data`):
   ```bash
   python -m src.data_prep
   ```
3. **Run Exploratory Data Analysis:**
   ```bash
   python -m src.eda
   ```
4. **Train, tune, evaluate, and export the best model:**
   ```bash
   python -m src.train
   ```
5. **Regenerate the Jupyter Notebook:**
   ```bash
   python -m src.build_notebook
   ```
6. **Launch the Streamlit interactive prototype:**
   ```bash
   streamlit run app.py
   ```

---

## References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease Dataset*. UCI Machine Learning Repository.
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
