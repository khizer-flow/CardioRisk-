"""Leakage-free model training, 5-fold stratified CV benchmarking, interpretation, and serialization."""

from __future__ import annotations

import json
import math

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    CATEGORICAL_LABELS,
    COMPARISON_CSV_PATH,
    CV_FOLDS,
    DATA_CLEAN_PATH,
    FEATURE_SHORT_NAMES,
    FIGURES_DIR,
    METADATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    PIPELINE_PATH,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


def build_preprocessor() -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer fitted strictly inside training folds."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_candidate_specs() -> list[dict]:
    """Define the three proposal models and compact, regularized hyperparameter grids."""
    return [
        {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
            "complexity_rank": 1,
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5, 7],
                "classifier__min_samples_leaf": [2, 4, 6],
                "classifier__class_weight": [None, "balanced"],
            },
            "complexity_rank": 2,
        },
        {
            "name": "Gradient Boosting",
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__n_estimators": [50, 100, 150],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3],
                "classifier__subsample": [0.8, 1.0],
            },
            "complexity_rank": 3,
        },
    ]


def friendly_encoded_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into readable labels."""
    if raw_name.startswith("num__"):
        col = raw_name.replace("num__", "", 1)
        return FEATURE_SHORT_NAMES.get(col, col)
    if raw_name.startswith("cat__"):
        rest = raw_name.replace("cat__", "", 1)
        for col in CATEGORICAL_FEATURES:
            prefix = f"{col}_"
            if rest.startswith(prefix):
                val_str = rest[len(prefix) :]
                try:
                    val = float(val_str)
                    label = CATEGORICAL_LABELS[col].get(val, val_str)
                except ValueError:
                    label = val_str
                return f"{FEATURE_SHORT_NAMES.get(col, col)}: {label}"
    return raw_name


def compute_screening_threshold(oof_proba: np.ndarray, y_true: np.ndarray, target_recall: float = 0.90) -> dict:
    """Select a high-sensitivity screening threshold from out-of-fold CV probabilities (no test leakage)."""
    thresholds = np.linspace(0.20, 0.70, 51)
    best = None
    for thr in thresholds:
        preds = (oof_proba >= thr).astype(int)
        rec = recall_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        if rec >= target_recall:
            if best is None or f1 > best["cv_oof_f1"] or (math.isclose(f1, best["cv_oof_f1"]) and thr > best["threshold"]):
                best = {
                    "threshold": round(float(thr), 2),
                    "target_recall": target_recall,
                    "cv_oof_recall": round(float(rec), 4),
                    "cv_oof_precision": round(float(prec), 4),
                    "cv_oof_f1": round(float(f1), 4),
                }
    if best is None:
        # Fallback to max F1 if target recall is unreachable inside [0.20, 0.70]
        f1_best = max(
            thresholds,
            key=lambda t: f1_score(y_true, (oof_proba >= t).astype(int), zero_division=0),
        )
        preds = (oof_proba >= f1_best).astype(int)
        best = {
            "threshold": round(float(f1_best), 2),
            "target_recall": target_recall,
            "cv_oof_recall": round(float(recall_score(y_true, preds)), 4),
            "cv_oof_precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "cv_oof_f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        }
    return best


def extract_model_native_importances(pipeline: Pipeline) -> tuple[list[dict], str]:
    """Extract standardized coefficients (LR) or Gini feature importances (trees) from fitted pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    names = [friendly_encoded_name(n) for n in pre.get_feature_names_out()]

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
        items = [
            {
                "feature": name,
                "importance": round(float(abs(w)), 4),
                "signed_weight": round(float(w), 4),
            }
            for name, w in zip(names, weights)
        ]
        kind = "Standardized Logistic Coefficient (|coef|)"
    elif hasattr(clf, "feature_importances_"):
        weights = clf.feature_importances_
        items = [
            {
                "feature": name,
                "importance": round(float(w), 4),
                "signed_weight": round(float(w), 4),
            }
            for name, w in zip(names, weights)
        ]
        kind = "Tree-Based Feature Importance"
    else:
        return [], "Unavailable"

    items.sort(key=lambda d: d["importance"], reverse=True)
    return items, kind


def plot_confusion_matrices(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Disease (0)", "Disease (1)"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        tm = res["test_metrics"]
        ax.set_title(
            f"{res['name']}\nRecall={tm['recall']:.3f} | F1={tm['f1']:.3f} | FN={cm[1, 0]}",
            fontweight="bold",
            fontsize=11,
            pad=10,
        )
        ax.grid(False)
    fig.suptitle("Held-Out Test Set Confusion Matrices (n = 61, 80/20 Stratified Split)", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_confusion_matrices.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(results: list[dict], y_test: np.ndarray) -> None:
    colors = ["#2E86AB", "#2A9D8F", "#D1495B"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for res, color in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_test_proba"])
        auc = res["test_metrics"]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{res['name']} (AUC = {auc:.3f})", color=color, linewidth=2.3)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, alpha=0.65, label="Random Chance (AUC = 0.500)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    ax.set_title("ROC Curves on Held-Out Test Set (n = 61)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_roc_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    best_name: str,
    perm_items: list[dict],
    native_items: list[dict],
    native_kind: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

    # Left: Original 13-feature permutation importance
    perm_df = pd.DataFrame(perm_items).sort_values("importance_mean", ascending=True)
    axes[0].barh(
        perm_df["label"],
        perm_df["importance_mean"],
        xerr=perm_df["importance_std"],
        color="#2E86AB",
        ecolor="#4A4E69",
        capsize=3,
        alpha=0.9,
    )
    axes[0].axvline(0, color="#666666", linestyle="--", linewidth=0.9)
    axes[0].set_xlabel("Mean ROC-AUC Drop on Permutation (Test Set)")
    axes[0].set_title(f"{best_name}: Permutation Importance\n(Original 13 Clinical Features)", fontweight="bold")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Right: Top 12 encoded features (signed if Logistic Regression)
    top_native = pd.DataFrame(native_items[:12]).iloc[::-1]
    if "Coefficient" in native_kind:
        colors = ["#D1495B" if v > 0 else "#2E86AB" for v in top_native["signed_weight"]]
        axes[1].barh(top_native["feature"], top_native["signed_weight"], color=colors, alpha=0.9)
        axes[1].axvline(0, color="#444444", linewidth=1.0)
        axes[1].set_xlabel("Standardized Coefficient (+ raises risk, - lowers risk)")
        axes[1].set_title(f"{best_name}: Top 12 Encoded Coefficients", fontweight="bold")
    else:
        axes[1].barh(top_native["feature"], top_native["importance"], color="#2A9D8F", alpha=0.9)
        axes[1].set_xlabel("Importance Score")
        axes[1].set_title(f"{best_name}: Top 12 Encoded Feature Importances", fontweight="bold")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("Model Interpretability & Key Cardiovascular Risk Factors", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR = COMPARISON_CSV_PATH.parent
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_CLEAN_PATH)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int).values

    # Stratified 80/20 split BEFORE any imputation, encoding, or scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "recall": "recall",
        "f1": "f1",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    print("=== CardioRisk Model Training & 5-Fold Stratified CV ===")
    print(f"Train size: {len(X_train)} (pos={y_train.sum()}, neg={len(y_train)-y_train.sum()})")
    print(f"Test size:  {len(X_test)} (pos={y_test.sum()}, neg={len(y_test)-y_test.sum()})")
    print(f"Missing in train: {X_train.isna().sum()[X_train.isna().sum() > 0].to_dict()}")
    print(f"Missing in test:  {X_test.isna().sum()[X_test.isna().sum() > 0].to_dict()}\n")

    results = []
    comparison_rows = []

    for spec in get_candidate_specs():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", spec["estimator"]),
            ]
        )
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=1,
            return_train_score=False,
        )
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        best_idx = grid.best_index_

        cv_metrics = {}
        for m in scoring:
            cv_metrics[f"{m}_mean"] = round(float(grid.cv_results_[f"mean_test_{m}"][best_idx]), 4)
            cv_metrics[f"{m}_std"] = round(float(grid.cv_results_[f"std_test_{m}"][best_idx]), 4)

        y_pred = best_pipe.predict(X_test)
        y_proba = best_pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        test_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        }

        # Clean param names for readability
        clean_params = {k.replace("classifier__", ""): v for k, v in grid.best_params_.items()}

        res = {
            "name": spec["name"],
            "complexity_rank": spec["complexity_rank"],
            "best_params": clean_params,
            "pipeline": best_pipe,
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
            "confusion_matrix": cm.tolist(),
            "counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "y_test_proba": y_proba,
        }
        results.append(res)

        comparison_rows.append(
            {
                "Model": spec["name"],
                "CV ROC-AUC (mean±std)": f"{cv_metrics['roc_auc_mean']:.3f} ± {cv_metrics['roc_auc_std']:.3f}",
                "CV Recall (mean±std)": f"{cv_metrics['recall_mean']:.3f} ± {cv_metrics['recall_std']:.3f}",
                "CV F1 (mean±std)": f"{cv_metrics['f1_mean']:.3f} ± {cv_metrics['f1_std']:.3f}",
                "CV Precision (mean±std)": f"{cv_metrics['precision_mean']:.3f} ± {cv_metrics['precision_std']:.3f}",
                "Test ROC-AUC": test_metrics["roc_auc"],
                "Test Recall": test_metrics["recall"],
                "Test F1": test_metrics["f1"],
                "Test Precision": test_metrics["precision"],
                "Test Accuracy": test_metrics["accuracy"],
                "FN (Missed Positive)": fn,
                "FP (False Alarm)": fp,
                "Best Hyperparameters": json.dumps(clean_params),
            }
        )

        print(f"--- {spec['name']} ---")
        print(f"  Best Params: {clean_params}")
        print(
            f"  CV  (5-fold): ROC-AUC={cv_metrics['roc_auc_mean']:.3f}±{cv_metrics['roc_auc_std']:.3f} | "
            f"Recall={cv_metrics['recall_mean']:.3f} | F1={cv_metrics['f1_mean']:.3f} | "
            f"Precision={cv_metrics['precision_mean']:.3f}"
        )
        print(
            f"  Test (n=61):  ROC-AUC={test_metrics['roc_auc']:.3f} | Recall={test_metrics['recall']:.3f} | "
            f"F1={test_metrics['f1']:.3f} | Precision={test_metrics['precision']:.3f} | "
            f"Acc={test_metrics['accuracy']:.3f} | TN={tn} FP={fp} FN={fn} TP={tp}\n"
        )

    # Save model comparison CSV
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(COMPARISON_CSV_PATH, index=False)

    # Healthcare-oriented selection: prioritize CV/Test Recall + F1 + ROC-AUC, tie-break by simplicity
    def selection_key(r: dict) -> tuple:
        # Composite screening score using CV (primary, avoids overfitting to small test set)
        cv_score = (
            0.40 * r["cv_metrics"]["recall_mean"]
            + 0.35 * r["cv_metrics"]["roc_auc_mean"]
            + 0.25 * r["cv_metrics"]["f1_mean"]
        )
        return (round(cv_score, 3), r["test_metrics"]["recall"], r["test_metrics"]["roc_auc"], -r["complexity_rank"])

    best_res = max(results, key=selection_key)
    best_pipe = best_res["pipeline"]

    # High-sensitivity screening threshold from out-of-fold CV probabilities (no test leakage)
    oof_proba = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    screening_threshold = compute_screening_threshold(oof_proba, y_train, target_recall=0.90)

    # Evaluate selected model at both 0.50 and screening threshold on test set (for reporting)
    thr_test_preds = (best_res["y_test_proba"] >= screening_threshold["threshold"]).astype(int)
    thr_cm = confusion_matrix(y_test, thr_test_preds)
    screening_threshold["test_recall"] = round(float(recall_score(y_test, thr_test_preds)), 4)
    screening_threshold["test_precision"] = round(float(precision_score(y_test, thr_test_preds, zero_division=0)), 4)
    screening_threshold["test_f1"] = round(float(f1_score(y_test, thr_test_preds, zero_division=0)), 4)
    screening_threshold["test_fn"] = int(thr_cm[1, 0])
    screening_threshold["test_fp"] = int(thr_cm[0, 1])

    # Interpretability: permutation importance on test set across original 13 clinical features
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=RANDOM_STATE,
    )
    perm_items = [
        {
            "feature": col,
            "label": FEATURE_SHORT_NAMES.get(col, col),
            "importance_mean": round(float(mean), 4),
            "importance_std": round(float(std), 4),
        }
        for col, mean, std in zip(ALL_FEATURES, perm.importances_mean, perm.importances_std)
    ]
    perm_items.sort(key=lambda d: d["importance_mean"], reverse=True)

    native_items, native_kind = extract_model_native_importances(best_pipe)

    # Reference cohort statistics (numeric medians/means by class) for Streamlit patient comparison
    cohort_stats = {}
    for col in NUMERIC_FEATURES:
        cohort_stats[col] = {
            "overall_median": round(float(df[col].median()), 2),
            "overall_mean": round(float(df[col].mean()), 2),
            "no_disease_mean": round(float(df.loc[df[TARGET_COL] == 0, col].mean()), 2),
            "disease_mean": round(float(df.loc[df[TARGET_COL] == 1, col].mean()), 2),
            "no_disease_median": round(float(df.loc[df[TARGET_COL] == 0, col].median()), 2),
            "disease_median": round(float(df.loc[df[TARGET_COL] == 1, col].median()), 2),
            "min": round(float(df[col].min()), 2),
            "max": round(float(df[col].max()), 2),
        }

    # Plots
    plot_confusion_matrices(results)
    plot_roc_curves(results, y_test)
    plot_feature_importance(best_res["name"], perm_items, native_items, native_kind)

    # Save best fitted pipeline
    joblib.dump(best_pipe, PIPELINE_PATH)

    # Save metadata JSON (without numpy arrays or estimator objects)
    metadata = {
        "best_model_name": best_res["name"],
        "best_model_params": best_res["best_params"],
        "selection_rationale": (
            "Selected using a healthcare-oriented composite 5-fold CV score "
            "(0.40 * Recall + 0.35 * ROC-AUC + 0.25 * F1), breaking ties by test Recall, "
            "test ROC-AUC, and model simplicity/interpretability."
        ),
        "screening_threshold": screening_threshold,
        "dataset_summary": {
            "total_records": int(len(df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "num_features": len(ALL_FEATURES),
            "missing_counts": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
            "class_counts": {
                "0": int((y == 0).sum()),
                "1": int((y == 1).sum()),
            },
            "disease_prevalence_pct": round(float(y.mean() * 100), 2),
        },
        "models": [
            {
                "name": r["name"],
                "best_params": r["best_params"],
                "cv_metrics": r["cv_metrics"],
                "test_metrics": r["test_metrics"],
                "confusion_matrix": r["confusion_matrix"],
                "counts": r["counts"],
            }
            for r in results
        ],
        "permutation_importance": perm_items,
        "native_importance_kind": native_kind,
        "native_importance": native_items,
        "cohort_stats": cohort_stats,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"=== Selected Best Model: {best_res['name']} ===")
    print(f"Recommended high-sensitivity screening threshold (OOF CV target recall >= 90%): {screening_threshold}")
    print("\nTop 5 Permutation Importances (Test Set ROC-AUC drop):")
    for item in perm_items[:5]:
        print(f"  {item['label']:20s}: {item['importance_mean']:+.4f} ± {item['importance_std']:.4f}")
    print(f"\nSaved pipeline:  {PIPELINE_PATH}")
    print(f"Saved metadata:  {METADATA_PATH}")
    print(f"Saved table:     {COMPARISON_CSV_PATH}")
    print(f"Saved eval figs: 06_confusion_matrices.png, 07_roc_curves.png, 08_feature_importance.png")


if __name__ == "__main__":
    main()
