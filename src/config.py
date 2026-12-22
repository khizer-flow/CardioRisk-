"""Shared paths, schema definitions, clinical labels, and hyperparameters for CardioRisk."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_RAW_PATH = DATA_RAW_DIR / "processed.cleveland.data"
DATA_CLEAN_PATH = DATA_PROCESSED_DIR / "heart_cleveland_clean.csv"
DATA_EDA_PATH = DATA_PROCESSED_DIR / "heart_cleveland_eda.csv"

MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "cardiorisk_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
TECHNICAL_REPORT_PATH = REPORTS_DIR / "technical_report.md"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOKS_DIR / "cardiorisk_analysis.ipynb"

# Raw UCI Cleveland schema (14 attributes)
RAW_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

# Predictor groups matching the project proposal
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
ALL_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
TARGET_COL = "target"

# Experiment settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Human-readable labels and units for plots, docs, and the Streamlit UI
FEATURE_DISPLAY_NAMES = {
    "age": "Age (years)",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol": "Serum Cholesterol (mg/dL)",
    "fbs": "Fasting Blood Sugar > 120 mg/dL",
    "restecg": "Resting ECG Result",
    "thalach": "Max Heart Rate Achieved (bpm)",
    "exang": "Exercise-Induced Angina",
    "oldpeak": "ST Depression (oldpeak)",
    "slope": "Slope of Peak Exercise ST Segment",
    "ca": "Major Vessels Colored by Fluoroscopy",
    "thal": "Thalassemia Stress Test Result",
}

FEATURE_SHORT_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain",
    "trestbps": "Resting BP",
    "chol": "Cholesterol",
    "fbs": "Fasting BS",
    "restecg": "Resting ECG",
    "thalach": "Max HR",
    "exang": "Exercise Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Slope",
    "ca": "Major Vessels (ca)",
    "thal": "Thalassemia",
}

CATEGORICAL_LABELS = {
    "sex": {
        0.0: "Female",
        1.0: "Male",
    },
    "cp": {
        1.0: "Typical angina",
        2.0: "Atypical angina",
        3.0: "Non-anginal pain",
        4.0: "Asymptomatic",
    },
    "fbs": {
        0.0: "No (<=120 mg/dL)",
        1.0: "Yes (>120 mg/dL)",
    },
    "restecg": {
        0.0: "Normal",
        1.0: "ST-T wave abnormality",
        2.0: "LV hypertrophy",
    },
    "exang": {
        0.0: "No",
        1.0: "Yes",
    },
    "slope": {
        1.0: "Upsloping",
        2.0: "Flat",
        3.0: "Downsloping",
    },
    "ca": {
        0.0: "0 vessels",
        1.0: "1 vessel",
        2.0: "2 vessels",
        3.0: "3 vessels",
    },
    "thal": {
        3.0: "Normal",
        6.0: "Fixed defect",
        7.0: "Reversible defect",
    },
}

TARGET_LABELS = {
    0: "No Heart Disease",
    1: "Heart Disease",
}
