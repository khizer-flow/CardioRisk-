"""CardioRisk Interactive Heart Disease Risk Screening Prototype (Streamlit)."""

from __future__ import annotations

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_LABELS,
    COMPARISON_CSV_PATH,
    FEATURE_DISPLAY_NAMES,
    FEATURE_SHORT_NAMES,
    FIGURES_DIR,
    METADATA_PATH,
    NUMERIC_FEATURES,
    PIPELINE_PATH,
)

st.set_page_config(
    page_title="CardioRisk — Heart Disease Risk Screening",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .disclaimer-box {
        background-color: #FFF4E5;
        border-left: 5px solid #E07A22;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 1rem;
        color: #5C3409;
        font-size: 0.92rem;
    }
    .risk-card {
        padding: 1.25rem;
        border-radius: 10px;
        border: 1px solid #E5E7EB;
        text-align: center;
        margin-bottom: 0.75rem;
    }
    .risk-low { background-color: #ECFDF5; border-color: #10B981; color: #065F46; }
    .risk-mod { background-color: #FFFBEB; border-color: #F59E0B; color: #92400E; }
    .risk-high { background-color: #FEF2F2; border-color: #EF4444; color: #991B1B; }
    .risk-pct { font-size: 2.6rem; font-weight: 800; margin: 0.15rem 0; }
    .risk-label { font-size: 1.05rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "Low-Risk Sample": {
        "age": 44,
        "sex": 0.0,
        "cp": 2.0,
        "trestbps": 118,
        "chol": 205,
        "fbs": 0.0,
        "restecg": 0.0,
        "thalach": 172,
        "exang": 0.0,
        "oldpeak": 0.2,
        "slope": 1.0,
        "ca": 0.0,
        "thal": 3.0,
    },
    "Moderate-Risk Sample": {
        "age": 56,
        "sex": 1.0,
        "cp": 3.0,
        "trestbps": 134,
        "chol": 248,
        "fbs": 0.0,
        "restecg": 2.0,
        "thalach": 146,
        "exang": 0.0,
        "oldpeak": 1.2,
        "slope": 2.0,
        "ca": 0.0,
        "thal": 3.0,
    },
    "High-Risk Sample": {
        "age": 62,
        "sex": 1.0,
        "cp": 4.0,
        "trestbps": 152,
        "chol": 286,
        "fbs": 1.0,
        "restecg": 2.0,
        "thalach": 118,
        "exang": 1.0,
        "oldpeak": 2.6,
        "slope": 2.0,
        "ca": 2.0,
        "thal": 7.0,
    },
}


@st.cache_resource
def load_pipeline():
    return joblib.load(PIPELINE_PATH)


@st.cache_data
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_comparison_table() -> pd.DataFrame:
    return pd.read_csv(COMPARISON_CSV_PATH)


def init_session_state() -> None:
    defaults = PRESETS["Moderate-Risk Sample"]
    for key, val in defaults.items():
        if f"in_{key}" not in st.session_state:
            st.session_state[f"in_{key}"] = val


def apply_preset(preset_name: str) -> None:
    for key, val in PRESETS[preset_name].items():
        st.session_state[f"in_{key}"] = val


def collect_patient_risk_flags(patient: dict) -> list[str]:
    flags = []
    if patient["cp"] == 4.0:
        flags.append("Asymptomatic chest pain category (73% disease rate in Cleveland cohort).")
    if patient["exang"] == 1.0:
        flags.append("Exercise-induced angina present (77% disease rate in cohort).")
    if patient["oldpeak"] >= 1.5:
        flags.append(f"Elevated ST depression (`oldpeak = {patient['oldpeak']:.1f}` vs. healthy mean ~0.6).")
    if patient["thal"] in (6.0, 7.0):
        flags.append(f"Thalassemia defect detected: {CATEGORICAL_LABELS['thal'][patient['thal']]}.")
    if patient["ca"] is not None and not pd.isna(patient["ca"]) and patient["ca"] >= 1.0:
        flags.append(f"{int(patient['ca'])} major vessel(s) colored by fluoroscopy.")
    if patient["thalach"] < 140:
        flags.append(f"Lower maximum heart rate (`{int(patient['thalach'])} bpm` vs. healthy mean ~158 bpm).")
    if patient["trestbps"] >= 140:
        flags.append(f"Elevated resting blood pressure (`{int(patient['trestbps'])} mm Hg`).")
    if patient["chol"] >= 260:
        flags.append(f"Elevated serum cholesterol (`{int(patient['chol'])} mg/dL`).")
    return flags


def plot_patient_vs_cohort(patient: dict, cohort_stats: dict):
    """Compare entered numeric metrics as normalized z-position relative to cohort healthy vs disease means."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    labels = []
    pct_positions = []
    no_dis_pts = []
    dis_pts = []

    for col in NUMERIC_FEATURES:
        cs = cohort_stats[col]
        lo, hi = cs["min"], cs["max"]
        span = hi - lo if hi > lo else 1.0
        labels.append(f"{FEATURE_SHORT_NAMES[col]}\n(You: {patient[col]})")
        pct_positions.append((float(patient[col]) - lo) / span * 100)
        no_dis_pts.append((cs["no_disease_mean"] - lo) / span * 100)
        dis_pts.append((cs["disease_mean"] - lo) / span * 100)

    y = np.arange(len(labels))
    for i in range(len(labels)):
        ax.plot([0, 100], [y[i], y[i]], color="#E5E7EB", linewidth=4, solid_capstyle="round", zorder=1)
    ax.scatter(no_dis_pts, y, color="#2E86AB", s=100, label="No-Disease Cohort Mean", zorder=3)
    ax.scatter(dis_pts, y, color="#D1495B", s=100, marker="s", label="Disease Cohort Mean", zorder=3)
    ax.scatter(pct_positions, y, color="#111827", s=150, marker="D", label="Entered Patient", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(-4, 104)
    ax.set_xlabel("Relative Position Within Cleveland Dataset Range (%)", fontsize=9.5)
    ax.set_title("Patient Numeric Profile vs. Cohort Averages", fontweight="bold", fontsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def main() -> None:
    if not PIPELINE_PATH.exists() or not METADATA_PATH.exists():
        st.error("Trained model artifacts not found. Run `python -m src.train` first.")
        st.stop()

    pipeline = load_pipeline()
    metadata = load_metadata()
    comp_df = load_comparison_table()
    init_session_state()

    # Header
    st.title("🫀 CardioRisk — Heart Disease Risk Screening")
    st.caption(
        "COMSATS University Islamabad, Abbottabad Campus · BS CS Data Science Fundamentals · "
        "Khizer Jahangir Khan (FA23-BCS-040) & Danial Talat (FA23-BCS-014)"
    )
    st.markdown(
        '<div class="disclaimer-box"><strong>Academic Prototype Notice:</strong> '
        "CardioRisk is an educational decision-support demo trained on the historical UCI Cleveland dataset "
        "(n = 303). It is <strong>not</strong> a certified medical diagnostic tool and must not be used for real clinical decisions.</div>",
        unsafe_allow_html=True,
    )

    tab_predict, tab_models, tab_eda, tab_about = st.tabs(
        ["🩺 Risk Predictor", "📊 Model Benchmarks", "🔍 Exploratory Data Analysis", "ℹ️ About & Methodology"]
    )

    # Sidebar controls shared cleanly
    with st.sidebar:
        st.header("Screening Settings")
        rec_thr = float(metadata["screening_threshold"]["threshold"])
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.20,
            max_value=0.80,
            value=0.50,
            step=0.01,
            help=(
                f"Standard threshold is 0.50. Out-of-fold CV analysis suggests {rec_thr:.2f} "
                f"to achieve ≥90% sensitivity (Recall) on screening."
            ),
        )
        st.caption(
            f"Recommended high-sensitivity threshold (OOF CV): **{rec_thr:.2f}** "
            f"(Recall ≈ {metadata['screening_threshold']['cv_oof_recall'] * 100:.1f}%)"
        )
        st.divider()
        st.subheader("Quick Patient Presets")
        for preset_name in PRESETS:
            if st.button(preset_name, width="stretch"):
                apply_preset(preset_name)
                st.rerun()
        st.divider()
        st.markdown(
            f"**Active Model:** {metadata['best_model_name']}  \n"
            f"**Dataset:** UCI Cleveland (n={metadata['dataset_summary']['total_records']})  \n"
            f"**CV ROC-AUC:** {next(m['cv_metrics']['roc_auc_mean'] for m in metadata['models'] if m['name'] == metadata['best_model_name']):.3f}"
        )

    # ---------------- TAB 1: RISK PREDICTOR ----------------
    with tab_predict:
        left_col, right_col = st.columns([1.25, 1.0], gap="large")

        with left_col:
            st.subheader("Patient Clinical Measurements")
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input(FEATURE_DISPLAY_NAMES["age"], min_value=20, max_value=100, step=1, key="in_age")
                sex = st.selectbox(
                    FEATURE_DISPLAY_NAMES["sex"],
                    options=[0.0, 1.0],
                    format_func=lambda v: CATEGORICAL_LABELS["sex"][v],
                    key="in_sex",
                )
                cp = st.selectbox(
                    FEATURE_DISPLAY_NAMES["cp"],
                    options=[1.0, 2.0, 3.0, 4.0],
                    format_func=lambda v: CATEGORICAL_LABELS["cp"][v],
                    key="in_cp",
                )
                trestbps = st.number_input(
                    FEATURE_DISPLAY_NAMES["trestbps"], min_value=80, max_value=220, step=1, key="in_trestbps"
                )
                chol = st.number_input(
                    FEATURE_DISPLAY_NAMES["chol"], min_value=100, max_value=600, step=1, key="in_chol"
                )
                fbs = st.selectbox(
                    FEATURE_DISPLAY_NAMES["fbs"],
                    options=[0.0, 1.0],
                    format_func=lambda v: CATEGORICAL_LABELS["fbs"][v],
                    key="in_fbs",
                )
                restecg = st.selectbox(
                    FEATURE_DISPLAY_NAMES["restecg"],
                    options=[0.0, 1.0, 2.0],
                    format_func=lambda v: CATEGORICAL_LABELS["restecg"][v],
                    key="in_restecg",
                )

            with c2:
                thalach = st.number_input(
                    FEATURE_DISPLAY_NAMES["thalach"], min_value=60, max_value=220, step=1, key="in_thalach"
                )
                exang = st.selectbox(
                    FEATURE_DISPLAY_NAMES["exang"],
                    options=[0.0, 1.0],
                    format_func=lambda v: CATEGORICAL_LABELS["exang"][v],
                    key="in_exang",
                )
                oldpeak = st.number_input(
                    FEATURE_DISPLAY_NAMES["oldpeak"], min_value=0.0, max_value=6.5, step=0.1, key="in_oldpeak"
                )
                slope = st.selectbox(
                    FEATURE_DISPLAY_NAMES["slope"],
                    options=[1.0, 2.0, 3.0],
                    format_func=lambda v: CATEGORICAL_LABELS["slope"][v],
                    key="in_slope",
                )
                ca = st.selectbox(
                    FEATURE_DISPLAY_NAMES["ca"],
                    options=[0.0, 1.0, 2.0, 3.0],
                    format_func=lambda v: CATEGORICAL_LABELS["ca"][v],
                    key="in_ca",
                )
                thal = st.selectbox(
                    FEATURE_DISPLAY_NAMES["thal"],
                    options=[3.0, 6.0, 7.0],
                    format_func=lambda v: CATEGORICAL_LABELS["thal"][v],
                    key="in_thal",
                )

            patient_row = {
                "age": float(age),
                "sex": float(sex),
                "cp": float(cp),
                "trestbps": float(trestbps),
                "chol": float(chol),
                "fbs": float(fbs),
                "restecg": float(restecg),
                "thalach": float(thalach),
                "exang": float(exang),
                "oldpeak": float(oldpeak),
                "slope": float(slope),
                "ca": float(ca),
                "thal": float(thal),
            }
            input_df = pd.DataFrame([patient_row])[ALL_FEATURES]

        with right_col:
            st.subheader("Screening Result")
            prob = float(pipeline.predict_proba(input_df)[0, 1])
            pct = prob * 100
            flagged = prob >= threshold

            if prob < 0.35:
                tier_class, tier_text = "risk-low", "Low Estimated Risk"
            elif prob < 0.65:
                tier_class, tier_text = "risk-mod", "Moderate Estimated Risk"
            else:
                tier_class, tier_text = "risk-high", "High Estimated Risk"

            flag_text = (
                f"FLAGGED for follow-up screening (≥ {threshold * 100:.0f}% threshold)"
                if flagged
                else f"Below screening alert threshold (< {threshold * 100:.0f}%)"
            )

            st.markdown(
                f"""
                <div class="risk-card {tier_class}">
                    <div class="risk-label">{tier_text}</div>
                    <div class="risk-pct">{pct:.1f}%</div>
                    <div>{flag_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob, 0.0), 1.0), text=f"Estimated Probability of Heart Disease: {pct:.1f}%")

            st.markdown("#### Patient-Specific Risk Flags")
            flags = collect_patient_risk_flags(patient_row)
            if flags:
                for f in flags:
                    st.markdown(f"- {f}")
            else:
                st.success("No major elevated clinical risk flags triggered by the rule-of-thumb checks.")

            st.markdown("#### Top Global Model Drivers")
            top_perm = pd.DataFrame(metadata["permutation_importance"][:6])[
                ["label", "importance_mean"]
            ].rename(columns={"label": "Clinical Feature", "importance_mean": "Permutation AUC Drop"})
            st.dataframe(top_perm, hide_index=True, width="stretch")

        st.divider()
        fig_cmp = plot_patient_vs_cohort(patient_row, metadata["cohort_stats"])
        st.pyplot(fig_cmp, width="stretch")
        plt.close(fig_cmp)

    # ---------------- TAB 2: MODEL BENCHMARKS ----------------
    with tab_models:
        st.subheader(f"Selected Production Model: {metadata['best_model_name']}")
        st.write(metadata["selection_rationale"])

        best_meta = next(m for m in metadata["models"] if m["name"] == metadata["best_model_name"])
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("CV ROC-AUC", f"{best_meta['cv_metrics']['roc_auc_mean']:.3f}")
        m2.metric("CV Recall", f"{best_meta['cv_metrics']['recall_mean']:.3f}")
        m3.metric("Test ROC-AUC", f"{best_meta['test_metrics']['roc_auc']:.3f}")
        m4.metric("Test Recall", f"{best_meta['test_metrics']['recall']:.3f}")
        m5.metric("Test F1-Score", f"{best_meta['test_metrics']['f1']:.3f}")

        st.markdown("#### Model Comparison Table (5-Fold Stratified CV & Held-Out Test Set)")
        st.dataframe(comp_df, hide_index=True, width="stretch")

        st.markdown("#### High-Sensitivity Screening Threshold Analysis (Out-of-Fold CV)")
        st_info = metadata["screening_threshold"]
        st.info(
            f"Tuning threshold strictly on out-of-fold training CV probabilities to hit ≥{st_info['target_recall']*100:.0f}% Recall "
            f"yields threshold **{st_info['threshold']:.2f}** (OOF Recall={st_info['cv_oof_recall']:.3f}, "
            f"OOF Precision={st_info['cv_oof_precision']:.3f}; Test Recall={st_info['test_recall']:.3f}, "
            f"Test FN={st_info['test_fn']}, Test FP={st_info['test_fp']})."
        )

        col_a, col_b = st.columns(2)
        with col_a:
            p_cm = FIGURES_DIR / "06_confusion_matrices.png"
            if p_cm.exists():
                st.image(str(p_cm), caption="Held-Out Test Set Confusion Matrices", width="stretch")
        with col_b:
            p_roc = FIGURES_DIR / "07_roc_curves.png"
            if p_roc.exists():
                st.image(str(p_roc), caption="ROC Curves on Held-Out Test Set", width="stretch")

        p_fi = FIGURES_DIR / "08_feature_importance.png"
        if p_fi.exists():
            st.image(str(p_fi), caption="Permutation Importance & Encoded Model Weights", width="stretch")

    # ---------------- TAB 3: EDA ----------------
    with tab_eda:
        ds = metadata["dataset_summary"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Patient Records", ds["total_records"])
        k2.metric("Clinical Predictors", ds["num_features"])
        k3.metric("Disease Prevalence", f"{ds['disease_prevalence_pct']:.1f}%")
        k4.metric("Raw Missing Values", sum(ds["missing_counts"].values()))
        st.caption(f"Missing values occurred only in `ca` ({ds['missing_counts'].get('ca', 0)}) and `thal` ({ds['missing_counts'].get('thal', 0)}), imputed inside training folds.")

        eda_figs = [
            ("01_target_distribution.png", "Target Class Distribution (No Heart Disease vs. Heart Disease)"),
            ("04_correlation_heatmap.png", "Feature Correlation Matrix (Lower Triangle)"),
            ("03_categorical_risk_rates.png", "Heart Disease Prevalence Across Categorical Clinical Indicators"),
            ("02_numeric_distributions.png", "Numeric Feature Distributions and Box Plots by Diagnosis"),
            ("05_age_sex_risk_patterns.png", "Age, Sex, and Max Heart Rate Risk Patterns"),
        ]
        for fname, caption in eda_figs:
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                st.image(str(fpath), caption=caption, width="stretch")

    # ---------------- TAB 4: ABOUT ----------------
    with tab_about:
        st.subheader("Project Overview")
        st.markdown(
            """
            **CardioRisk** implements the full six-stage Data Science lifecycle outlined in the project proposal:
            1. **Data Ingestion & Cleaning:** Load UCI Cleveland dataset (`303 × 14`), binarize diagnosis (`num > 0`), audit duplicates and missing values (`ca`, `thal`).
            2. **Exploratory Data Analysis:** Distributions, class balance, correlation heatmap, and risk-rate comparisons across demographics and clinical tests.
            3. **Feature Engineering (Leakage-Free):** Stratified 80/20 split *prior* to fitting median/mode imputers, `StandardScaler`, and `OneHotEncoder` inside a `ColumnTransformer`.
            4. **Model Training:** 5-fold stratified `GridSearchCV` across **Logistic Regression**, **Random Forest**, and **Gradient Boosting**.
            5. **Evaluation & Interpretation:** Healthcare-oriented scoring emphasizing **Recall**, **F1-score**, **Precision**, and **ROC-AUC**, plus confusion matrices and permutation feature importance.
            6. **Prototype Deployment:** Serialized Scikit-learn pipeline (`models/cardiorisk_pipeline.joblib`) served through this interactive Streamlit app.

            **Limitations & Academic Scope**
            - **Not a medical device:** Outputs are educational risk estimates from a small historical cohort (Janosi et al., 1988).
            - **Small sample size ($n = 303$):** Complex models risk overfitting; mitigated via cross-validation, regularization, and shallow tree depths.
            - **Generalizability:** Retraining and external validation on contemporary local clinical data are required prior to any real-world application.

            **References**
            - Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease Dataset*. UCI Machine Learning Repository.
            - Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
            """
        )


if __name__ == "__main__":
    main()
