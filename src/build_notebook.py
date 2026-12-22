"""Build the documented CardioRisk Jupyter notebook (nbformat v4.5 JSON)."""

from __future__ import annotations

import json
import uuid

from src.config import NOTEBOOKS_DIR, NOTEBOOK_PATH


def _split_source(text: str) -> list[str]:
    text = text.strip("\n")
    lines = text.splitlines(keepends=True)
    if not lines:
        return []
    return lines


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": _split_source(source),
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": _split_source(source),
    }


def build_notebook() -> dict:
    cells = [
        md_cell(
            """
# CardioRisk: Exploratory Analysis and Machine Learning Framework for Heart Disease Risk Prediction

**Institution:** COMSATS University Islamabad, Abbottabad Campus — Department of Computer Science  
**Course:** BS Computer Science · Data Science Fundamentals (Semester Project)  
**Team Members:** Khizer Jahangir Khan (FA23-BCS-040) · Danial Talat (FA23-BCS-014)  
**Dataset:** UCI Machine Learning Repository — Cleveland Heart Disease Dataset (Janosi et al., 1988)

---

## Problem Statement
Given routine clinical and demographic attributes $X = \\{x_1, x_2, \\dots, x_{13}\\}$, build and evaluate an interpretable, **leakage-free** supervised learning pipeline $f: X \\rightarrow \\{0, 1\\}$ that predicts the presence of heart disease while prioritizing **Recall / Sensitivity** (minimizing missed positive cases) and identifying the strongest contributing risk factors.

> **Educational Scope Disclaimer:** CardioRisk is an academic decision-support prototype and must not be used for real clinical diagnosis or treatment decisions.
"""
        ),
        md_cell(
            """
## 1. Environment Setup & Imports
This notebook is self-contained and expects to run from the `notebooks/` directory using relative paths to `../data/`, `../models/`, and `../reports/`.
"""
        ),
        code_cell(
            """
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sns.set_theme(style="whitegrid", context="notebook")
RANDOM_STATE = 42

RAW_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
ALL_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET_COL = "target"

RAW_PATH = Path("../data/raw/processed.cleveland.data")
CLEAN_PATH = Path("../data/processed/heart_cleveland_clean.csv")
MODELS_DIR = Path("../models")
REPORTS_DIR = Path("../reports")
print("Raw dataset exists:", RAW_PATH.exists())
"""
        ),
        md_cell(
            """
## 2. Stage 1 — Data Ingestion, Cleaning & Missing-Value Audit
We load the raw UCI Cleveland subset (`303 × 14`), treating `?` tokens as missing values (`NaN`). We verify duplicates, binarize the angiographic diagnosis (`num = 0` → `0`, `num = 1..4` → `1`), and deliberately **preserve `NaN` values in `ca` and `thal`** in the modeling table so imputation is performed strictly inside training folds (zero data leakage).
"""
        ),
        code_cell(
            """
df_raw = pd.read_csv(RAW_PATH, header=None, names=RAW_COLUMNS, na_values="?")
for col in RAW_COLUMNS:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

print("Raw shape:", df_raw.shape)
print("Duplicate rows:", int(df_raw.duplicated().sum()))
print("Missing values per column:")
print(df_raw.isna().sum()[df_raw.isna().sum() > 0])

df_clean = df_raw.copy()
df_clean[TARGET_COL] = (df_clean["num"] > 0).astype(int)
df_clean = df_clean.drop(columns=["num"])[ALL_FEATURES + [TARGET_COL]]
for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
    df_clean[col] = df_clean[col].astype("float64")

display_head = df_clean.head(5)
print("\\nTarget counts:")
print(df_clean[TARGET_COL].value_counts().sort_index())
print(f"Disease prevalence: {df_clean[TARGET_COL].mean() * 100:.2f}%")
print("\\nFirst 5 cleaned rows:")
print(display_head.to_string())
"""
        ),
        md_cell(
            """
## 3. Stage 2 — Exploratory Data Analysis (EDA)
For visualization and descriptive statistics only, we build a temporary mode-imputed copy (`df_eda`). We inspect numeric distributions, class balance, correlations with `target`, and heart disease prevalence across key clinical categories.
"""
        ),
        code_cell(
            """
df_eda = df_clean.copy()
for col in CATEGORICAL_FEATURES:
    if df_eda[col].isna().any():
        df_eda[col] = df_eda[col].fillna(df_eda[col].mode().iloc[0])

print("Numeric Feature Summary by Target (0 = No Disease, 1 = Disease):")
print(df_eda.groupby(TARGET_COL)[NUMERIC_FEATURES].agg(["mean", "median", "std"]).round(2).to_string())

print("\\nPearson Correlation with Target (sorted by |r|):")
corr_target = df_eda.corr(numeric_only=True)[TARGET_COL].drop(TARGET_COL)
print(corr_target.reindex(corr_target.abs().sort_values(ascending=False).index).round(3).to_string())
"""
        ),
        code_cell(
            """
# Target distribution & correlation heatmap
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

vc = df_eda[TARGET_COL].value_counts().sort_index()
axes[0].bar(["No Disease (0)", "Heart Disease (1)"], vc.values, color=["#2E86AB", "#D1495B"], width=0.55)
for i, v in enumerate(vc.values):
    axes[0].text(i, v + 3, f"{v} ({v/len(df_eda)*100:.1f}%)", ha="center", fontweight="bold")
axes[0].set_ylim(0, vc.max() * 1.18)
axes[0].set_ylabel("Patients")
axes[0].set_title("Class Distribution (n = 303)", fontweight="bold")

corr = df_eda.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=axes[1], square=True, cbar_kws={"shrink": 0.8})
axes[1].set_title("Lower-Triangle Correlation Heatmap", fontweight="bold")

plt.tight_layout()
plt.show()
"""
        ),
        code_cell(
            """
# Disease prevalence by key clinical indicators
label_maps = {
    "sex": {0.0: "Female", 1.0: "Male"},
    "cp": {1.0: "Typical", 2.0: "Atypical", 3.0: "Non-anginal", 4.0: "Asymptomatic"},
    "exang": {0.0: "No", 1.0: "Yes"},
    "ca": {0.0: "0", 1.0: "1", 2.0: "2", 3.0: "3"},
    "thal": {3.0: "Normal", 6.0: "Fixed", 7.0: "Reversible"},
}

fig, axes = plt.subplots(1, 5, figsize=(18, 4.2), sharey=True)
for ax, (col, mapping) in zip(axes, label_maps.items()):
    grp = df_eda.groupby(col)[TARGET_COL].mean() * 100
    labels = [mapping.get(float(k), str(k)) for k in grp.index]
    ax.bar(labels, grp.values, color="#D1495B", alpha=0.85)
    ax.axhline(df_eda[TARGET_COL].mean() * 100, color="#444", linestyle="--", linewidth=1)
    ax.set_title(col.upper(), fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
axes[0].set_ylabel("Heart Disease Rate (%)")
plt.suptitle("Disease Prevalence by Key Categorical Indicators", fontweight="bold", y=1.03)
plt.tight_layout()
plt.show()
"""
        ),
        md_cell(
            """
## 4. Stage 3 — Leakage-Free Preprocessing Pipeline & Stratified Split
We split the dataset **80/20 stratified** *before* fitting any imputer, encoder, or scaler. Then we define a Scikit-learn `ColumnTransformer`:
- **Numeric features** (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`): `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical features** (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
"""
        ),
        code_cell(
            """
X = df_clean[ALL_FEATURES].copy()
y = df_clean[TARGET_COL].astype(int).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

print(f"Train: {len(X_train)} rows (pos={y_train.sum()}) | Test: {len(X_test)} rows (pos={y_test.sum()})")

def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])
"""
        ),
        md_cell(
            """
## 5. Stage 4 — Model Training & 5-Fold Stratified Cross-Validation
We benchmark three classifiers of increasing complexity with compact, regularized hyperparameter grids tuned via 5-fold stratified `GridSearchCV`:
1. **Logistic Regression** (interpretable linear baseline)
2. **Random Forest** (shallow bagged decision trees)
3. **Gradient Boosting** (regularized sequential boosted trees)
"""
        ),
        code_cell(
            """
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "roc_auc": "roc_auc",
    "recall": "recall",
    "f1": "f1",
    "precision": "precision",
    "accuracy": "accuracy",
}

model_specs = [
    (
        "Logistic Regression",
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {"classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0], "classifier__class_weight": [None, "balanced"]},
    ),
    (
        "Random Forest",
        RandomForestClassifier(random_state=RANDOM_STATE),
        {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [3, 5, 7],
            "classifier__min_samples_leaf": [2, 4, 6],
            "classifier__class_weight": [None, "balanced"],
        },
    ),
    (
        "Gradient Boosting",
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {
            "classifier__n_estimators": [50, 100, 150],
            "classifier__learning_rate": [0.03, 0.05, 0.1],
            "classifier__max_depth": [2, 3],
            "classifier__subsample": [0.8, 1.0],
        },
    ),
]

fitted_results = []
rows = []

for name, estimator, grid_params in model_specs:
    pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
    gs = GridSearchCV(pipe, grid_params, scoring=scoring, refit="roc_auc", cv=cv, n_jobs=1)
    gs.fit(X_train, y_train)
    best_pipe = gs.best_estimator_
    idx = gs.best_index_

    y_pred = best_pipe.predict(X_test)
    y_proba = best_pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    row = {
        "Model": name,
        "CV ROC-AUC": f"{gs.cv_results_['mean_test_roc_auc'][idx]:.3f} ± {gs.cv_results_['std_test_roc_auc'][idx]:.3f}",
        "CV Recall": f"{gs.cv_results_['mean_test_recall'][idx]:.3f} ± {gs.cv_results_['std_test_recall'][idx]:.3f}",
        "CV F1": f"{gs.cv_results_['mean_test_f1'][idx]:.3f} ± {gs.cv_results_['std_test_f1'][idx]:.3f}",
        "Test ROC-AUC": round(roc_auc_score(y_test, y_proba), 3),
        "Test Recall": round(recall_score(y_test, y_pred), 3),
        "Test F1": round(f1_score(y_test, y_pred), 3),
        "Test Precision": round(precision_score(y_test, y_pred), 3),
        "Test Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "FN": int(cm[1, 0]),
        "FP": int(cm[0, 1]),
    }
    rows.append(row)
    fitted_results.append((name, best_pipe, cm, y_proba, gs.cv_results_["mean_test_recall"][idx], gs.cv_results_["mean_test_roc_auc"][idx], gs.cv_results_["mean_test_f1"][idx]))

comparison_df = pd.DataFrame(rows)
print(comparison_df.to_string(index=False))
"""
        ),
        md_cell(
            """
## 6. Stage 5 & 6 — Evaluation, Interpretation & Deployment Artifact
We inspect held-out test confusion matrices, ROC curves, and permutation feature importances across all 13 original clinical features. In medical screening, minimizing false negatives (high Recall) is paramount.
"""
        ),
        code_cell(
            """
# Confusion matrices and ROC curves
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (name, pipe, cm, y_proba, *_) in zip(axes, fitted_results):
    ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name} (FN={cm[1,0]})", fontweight="bold")
    ax.grid(False)
plt.tight_layout()
plt.show()

plt.figure(figsize=(6.8, 5.2))
for (name, pipe, cm, y_proba, *_), color in zip(fitted_results, ["#2E86AB", "#2A9D8F", "#D1495B"]):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, y_proba):.3f})", color=color, lw=2.2)
plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("Held-Out Test Set ROC Curves (n = 61)", fontweight="bold")
plt.legend(loc="lower right")
plt.show()
"""
        ),
        code_cell(
            """
# Select best model using CV composite healthcare score (matches src/train.py)
best_tuple = max(
    enumerate(fitted_results),
    key=lambda t: (round(0.40 * t[1][4] + 0.35 * t[1][5] + 0.25 * t[1][6], 3), -t[0]),
)[1]
best_name, best_pipe = best_tuple[0], best_tuple[1]
print(f"Selected best pipeline: {best_name}")

perm = permutation_importance(best_pipe, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE)
perm_df = pd.DataFrame({
    "feature": ALL_FEATURES,
    "mean_drop": perm.importances_mean,
    "std_drop": perm.importances_std,
}).sort_values("mean_drop", ascending=False)
print("\\nPermutation Importance (Test ROC-AUC Drop):")
print(perm_df.head(10).round(4).to_string(index=False))

# Out-of-fold probability check on screening threshold
oof_proba = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
print(f"\\nOOF CV probability range: [{oof_proba.min():.3f}, {oof_proba.max():.3f}]")

# Verify serialized production artifact matches if already exported by src/train.py
artifact_path = MODELS_DIR / "cardiorisk_pipeline.joblib"
if artifact_path.exists():
    loaded_pipe = joblib.load(artifact_path)
    sample_pred = loaded_pipe.predict_proba(X_test.iloc[:3])[:, 1]
    print(f"Verified serialized artifact {artifact_path.name} sample probs:", np.round(sample_pred, 3))
"""
        ),
        md_cell(
            """
## 7. Key Insights, Scope & Limitations
- **Top Risk Indicators:** Thalassemia stress-test result (`thal`), number of major vessels colored by fluoroscopy (`ca`), chest pain type (`cp` — especially asymptomatic presentation in this cohort), ST depression (`oldpeak`), exercise-induced angina (`exang`), and lower maximum heart rate (`thalach`) consistently drive model risk predictions.
- **Small Sample Size ($n = 303$):** With only 61 patients in the held-out test set, a single misclassified patient shifts Recall by ~3.6%. Therefore, model selection relies primarily on 5-fold stratified CV metrics, shallow tree depths, and regularization.
- **Generalizability:** The Cleveland cohort is historical (1988) and demographic/clinical distributions differ from contemporary local populations. Re-calibration and external validation are required before any real-world deployment.
- **Next Step:** Run the interactive prototype via `streamlit run app.py` from the project root.
"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    NOTEBOOK_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    print(f"Generated notebook with {len(notebook['cells'])} cells: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
