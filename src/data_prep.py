"""Data ingestion, validation, cleaning, and preparation for the UCI Cleveland dataset."""

from __future__ import annotations

import pandas as pd

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_CLEAN_PATH,
    DATA_EDA_PATH,
    DATA_PROCESSED_DIR,
    DATA_RAW_PATH,
    NUMERIC_FEATURES,
    RAW_COLUMNS,
    TARGET_COL,
)


def load_raw_data(raw_path=DATA_RAW_PATH) -> pd.DataFrame:
    """Load the raw UCI processed.cleveland.data file with '?' treated as NaN."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Download processed.cleveland.data first."
        )
    df = pd.read_csv(raw_path, header=None, names=RAW_COLUMNS, na_values="?")
    return df


def clean_dataset(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate schema, check duplicates, binarize target, and keep NaNs for pipeline imputation."""
    if df_raw.shape != (303, 14):
        raise ValueError(f"Expected raw dataset shape (303, 14), got {df_raw.shape}")

    df = df_raw.copy()

    # Convert all columns to numeric cleanly
    for col in RAW_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = df.isna().sum()
    missing_report = {k: int(v) for k, v in missing_before[missing_before > 0].items()}

    # Check and drop exact duplicates if present
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Binarize target: 0 = absence, 1-4 = presence of heart disease
    df[TARGET_COL] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])

    # Standardize column order and dtypes (float64 for predictors so NaNs & OHE match at inference)
    df = df[ALL_FEATURES + [TARGET_COL]].copy()
    for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        df[col] = df[col].astype("float64")
    df[TARGET_COL] = df[TARGET_COL].astype("int64")

    summary = {
        "raw_rows": int(len(df_raw)),
        "raw_cols": int(df_raw.shape[1]),
        "duplicates_removed": duplicate_count,
        "clean_rows": int(len(df)),
        "clean_cols": int(df.shape[1]),
        "missing_counts": missing_report,
        "total_missing": int(sum(missing_report.values())),
        "target_counts": {int(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()},
    }
    return df, summary


def build_eda_copy(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Create a mode/median-imputed copy strictly for EDA visualizations and summaries."""
    df_eda = df_clean.copy()
    imputed_values = {}

    for col in NUMERIC_FEATURES:
        if df_eda[col].isna().any():
            val = float(df_eda[col].median())
            df_eda[col] = df_eda[col].fillna(val)
            imputed_values[col] = val

    for col in CATEGORICAL_FEATURES:
        if df_eda[col].isna().any():
            val = float(df_eda[col].mode().iloc[0])
            df_eda[col] = df_eda[col].fillna(val)
            imputed_values[col] = val

    return df_eda, imputed_values


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data()
    df_clean, summary = clean_dataset(df_raw)
    df_eda, imputed_values = build_eda_copy(df_clean)

    df_clean.to_csv(DATA_CLEAN_PATH, index=False)
    df_eda.to_csv(DATA_EDA_PATH, index=False)

    print("=== CardioRisk Data Preparation Summary ===")
    print(f"Raw shape:           {summary['raw_rows']} rows x {summary['raw_cols']} columns")
    print(f"Duplicates removed:  {summary['duplicates_removed']}")
    print(f"Clean shape:         {summary['clean_rows']} rows x {summary['clean_cols']} columns")
    print(f"Missing values:      {summary['missing_counts']} (total={summary['total_missing']})")
    print(f"Target distribution: {summary['target_counts']}")
    pos_rate = summary["target_counts"].get(1, 0) / summary["clean_rows"] * 100
    print(f"Disease prevalence:  {pos_rate:.2f}%")
    print(f"EDA-only imputations:{imputed_values}")
    print(f"Saved clean dataset (NaNs kept for CV pipelines): {DATA_CLEAN_PATH}")
    print(f"Saved EDA dataset (imputed for plotting):         {DATA_EDA_PATH}")


if __name__ == "__main__":
    main()
