"""Exploratory Data Analysis script for CardioRisk.

Reads the clean dataset (for missing-value audit) and EDA copy (for charts),
prints statistical summaries, and writes publication-grade figures to reports/figures/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CATEGORICAL_FEATURES,
    CATEGORICAL_LABELS,
    DATA_CLEAN_PATH,
    DATA_EDA_PATH,
    FEATURE_DISPLAY_NAMES,
    FEATURE_SHORT_NAMES,
    FIGURES_DIR,
    NUMERIC_FEATURES,
    TARGET_COL,
    TARGET_LABELS,
)

PALETTE = {0: "#2E86AB", 1: "#D1495B"}


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def plot_target_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET_COL].value_counts().sort_index()
    total = len(df)
    labels = [f"{k}: {TARGET_LABELS[k]}" for k in counts.index]
    colors = [PALETTE[k] for k in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    bars = ax.bar(labels, counts.values, color=colors, width=0.55, edgecolor="white", linewidth=1.2)
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#222222",
        )

    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of Patients")
    ax.set_title("Heart Disease Diagnosis Class Distribution (n = 303)", fontweight="bold", pad=12)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES_DIR / "01_target_distribution.png")
    plt.close(fig)


def plot_numeric_distributions(df: pd.DataFrame) -> None:
    df_plot = df.copy()
    df_plot["Diagnosis"] = df_plot[TARGET_COL].map(TARGET_LABELS)
    hue_order = [TARGET_LABELS[0], TARGET_LABELS[1]]
    hue_palette = {TARGET_LABELS[0]: PALETTE[0], TARGET_LABELS[1]: PALETTE[1]}

    fig, axes = plt.subplots(len(NUMERIC_FEATURES), 2, figsize=(13, 18))
    for i, col in enumerate(NUMERIC_FEATURES):
        ax_hist = axes[i, 0]
        ax_box = axes[i, 1]
        display = FEATURE_DISPLAY_NAMES[col]

        sns.histplot(
            data=df_plot,
            x=col,
            hue="Diagnosis",
            hue_order=hue_order,
            palette=hue_palette,
            kde=True,
            stat="density",
            common_norm=False,
            alpha=0.35,
            ax=ax_hist,
        )
        ax_hist.set_title(f"{FEATURE_SHORT_NAMES[col]} Distribution by Diagnosis", fontweight="bold")
        ax_hist.set_xlabel(display)
        ax_hist.set_ylabel("Density")

        sns.boxplot(
            data=df_plot,
            x="Diagnosis",
            y=col,
            order=hue_order,
            hue="Diagnosis",
            hue_order=hue_order,
            palette=hue_palette,
            legend=False,
            width=0.5,
            ax=ax_box,
        )
        ax_box.set_title(f"{FEATURE_SHORT_NAMES[col]} Box Plot by Diagnosis", fontweight="bold")
        ax_box.set_xlabel("")
        ax_box.set_ylabel(display)

    fig.suptitle("Numeric Clinical Feature Distributions and Class Separation", fontsize=15, fontweight="bold", y=1.002)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_numeric_distributions.png")
    plt.close(fig)


def plot_categorical_risk_rates(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    axes_flat = axes.ravel()

    for ax, col in zip(axes_flat, CATEGORICAL_FEATURES):
        mapping = CATEGORICAL_LABELS[col]
        stats = (
            df.groupby(col)[TARGET_COL]
            .agg(["mean", "count"])
            .reset_index()
            .sort_values(col)
        )
        stats["label"] = stats[col].map(lambda v: mapping.get(float(v), str(v)))
        stats["rate_pct"] = stats["mean"] * 100

        bar_colors = [
            "#D1495B" if r >= 55 else ("#EDAE49" if r >= 35 else "#2E86AB")
            for r in stats["rate_pct"]
        ]
        bars = ax.bar(stats["label"], stats["rate_pct"], color=bar_colors, edgecolor="white", width=0.6)
        ax.axhline(
            df[TARGET_COL].mean() * 100,
            color="#555555",
            linestyle="--",
            linewidth=1.1,
            label=f"Cohort Avg ({df[TARGET_COL].mean() * 100:.1f}%)",
        )

        for bar, (_, row) in zip(bars, stats.iterrows()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.8,
                f"{row['rate_pct']:.0f}%\n(n={int(row['count'])})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

        ax.set_ylim(0, 112)
        ax.set_ylabel("Disease Rate (%)")
        ax.set_title(FEATURE_DISPLAY_NAMES[col], fontweight="bold", pad=8)
        ax.tick_params(axis="x", rotation=15)
        ax.legend(loc="upper right", fontsize=8, frameon=True)
        ax.grid(axis="x", visible=False)

    fig.suptitle("Heart Disease Prevalence Across Categorical Clinical Factors", fontsize=15, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_categorical_risk_rates.png")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    rename_map = {**FEATURE_SHORT_NAMES, TARGET_COL: "Target (Disease)"}
    corr = df.rename(columns=rename_map).corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Lower Triangle)", fontsize=14, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_correlation_heatmap.png")
    plt.close(fig)


def plot_age_sex_risk_patterns(df: pd.DataFrame) -> None:
    df_plot = df.copy()
    df_plot["Sex Label"] = df_plot["sex"].map(CATEGORICAL_LABELS["sex"])
    df_plot["Diagnosis"] = df_plot[TARGET_COL].map(TARGET_LABELS)
    hue_order = [TARGET_LABELS[0], TARGET_LABELS[1]]
    hue_palette = {TARGET_LABELS[0]: PALETTE[0], TARGET_LABELS[1]: PALETTE[1]}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    sns.boxplot(
        data=df_plot,
        x="Sex Label",
        y="age",
        hue="Diagnosis",
        hue_order=hue_order,
        palette=hue_palette,
        width=0.6,
        ax=axes[0],
    )
    axes[0].set_title("Age Distribution by Sex and Diagnosis", fontweight="bold")
    axes[0].set_xlabel("Sex")
    axes[0].set_ylabel("Age (years)")

    sns.scatterplot(
        data=df_plot,
        x="age",
        y="thalach",
        hue="Diagnosis",
        hue_order=hue_order,
        style="Sex Label",
        palette=hue_palette,
        alpha=0.82,
        s=70,
        ax=axes[1],
    )
    axes[1].set_title("Max Heart Rate vs. Age by Diagnosis & Sex", fontweight="bold")
    axes[1].set_xlabel("Age (years)")
    axes[1].set_ylabel("Max Heart Rate Achieved (bpm)")
    axes[1].legend(fontsize=8.5, frameon=True, loc="lower left")

    fig.suptitle("Demographic & Exercise Capacity Risk Patterns", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_age_sex_risk_patterns.png")
    plt.close(fig)


def print_summary(df_clean: pd.DataFrame, df_eda: pd.DataFrame) -> None:
    print("=== CardioRisk Exploratory Data Analysis Summary ===")
    print(f"Records: {len(df_eda)} | Features: {df_eda.shape[1] - 1} | Target: {TARGET_COL}")
    missing = df_clean.isna().sum()
    print("Missing values (pre-imputation):", missing[missing > 0].to_dict())

    print("\n--- Class Balance ---")
    vc = df_eda[TARGET_COL].value_counts().sort_index()
    for k, v in vc.items():
        print(f"  {k} ({TARGET_LABELS[k]}): {v} ({v / len(df_eda) * 100:.2f}%)")

    print("\n--- Numeric Features Summary by Target ---")
    for col in NUMERIC_FEATURES:
        grp = df_eda.groupby(TARGET_COL)[col]
        stats = {}
        for k, s in grp:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            stats[k] = f"mean={s.mean():.1f}, std={s.std():.1f}, med={s.median():.1f}, IQR={q3-q1:.1f}"
        print(f"  {col:10s} | No Disease: {stats[0]} | Disease: {stats[1]}")

    print("\n--- Correlations with Target (Pearson r, sorted by |r|) ---")
    corr_target = df_eda.corr(numeric_only=True)[TARGET_COL].drop(TARGET_COL)
    corr_sorted = corr_target.reindex(corr_target.abs().sort_values(ascending=False).index)
    for col, val in corr_sorted.items():
        print(f"  {col:10s}: {val:+.3f}")

    print("\n--- Disease Prevalence by Key Categories ---")
    for col in ["sex", "cp", "exang", "ca", "thal"]:
        rates = df_eda.groupby(col)[TARGET_COL].agg(["mean", "count"])
        parts = [
            f"{CATEGORICAL_LABELS[col].get(float(idx), idx)}: {row['mean']*100:.1f}% (n={int(row['count'])})"
            for idx, row in rates.iterrows()
        ]
        print(f"  {col:6s}: " + " | ".join(parts))


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    df_clean = pd.read_csv(DATA_CLEAN_PATH)
    df_eda = pd.read_csv(DATA_EDA_PATH)

    print_summary(df_clean, df_eda)

    plot_target_distribution(df_eda)
    plot_numeric_distributions(df_eda)
    plot_categorical_risk_rates(df_eda)
    plot_correlation_heatmap(df_eda)
    plot_age_sex_risk_patterns(df_eda)

    saved = sorted(p.name for p in FIGURES_DIR.glob("0[1-5]_*.png"))
    print(f"\nSaved {len(saved)} EDA figures to {FIGURES_DIR}: {saved}")


if __name__ == "__main__":
    main()
