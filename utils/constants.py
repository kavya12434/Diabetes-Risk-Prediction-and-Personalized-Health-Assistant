"""
DiaWise-AI Constants & Configuration
=====================================
Central configuration for feature definitions, health thresholds,
recommendation rules, and UI styling constants.
"""

import os

# ============================================
# Directory Paths
# ============================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# ============================================
# Dataset Configuration
# ============================================
DATASET_URL = (
    "https://raw.githubusercontent.com/npradaschnor/"
    "Pima-Indians-Diabetes-Dataset/master/diabetes.csv"
)
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw", "diabetes.csv")
PROCESSED_TRAIN_PATH = os.path.join(DATA_DIR, "processed", "train_engineered.csv")
PROCESSED_TEST_PATH = os.path.join(DATA_DIR, "processed", "test_engineered.csv")

# ============================================
# Feature Definitions
# ============================================
ORIGINAL_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Columns where 0 is physiologically invalid (represent missing data)
ZERO_INVALID_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

ENGINEERED_FEATURES = [
    "Glucose_Age_Interaction",
    "BMI_Age_Interaction",
    "Glucose_Insulin_Ratio",
    "Insulin_Efficiency",
    "High_Glucose",
    "High_BMI",
    "High_BloodPressure",
    "Risk_Score",
]

ALL_FEATURES = ORIGINAL_FEATURES + ENGINEERED_FEATURES

# ============================================
# Feature Metadata (for UI tooltips)
# ============================================
FEATURE_INFO = {
    "Pregnancies": {
        "label": "Number of Pregnancies",
        "unit": "",
        "min": 0, "max": 20, "default": 1,
        "description": "Total number of pregnancies",
    },
    "Glucose": {
        "label": "Glucose Level",
        "unit": "mg/dL",
        "min": 0, "max": 300, "default": 120,
        "description": "Plasma glucose concentration (2hr OGTT). Normal fasting: <100 mg/dL",
    },
    "BloodPressure": {
        "label": "Blood Pressure",
        "unit": "mm Hg",
        "min": 0, "max": 200, "default": 72,
        "description": "Diastolic blood pressure. Normal: <80 mm Hg",
    },
    "SkinThickness": {
        "label": "Skin Thickness",
        "unit": "mm",
        "min": 0, "max": 100, "default": 23,
        "description": "Triceps skin fold thickness (subcutaneous fat indicator)",
    },
    "Insulin": {
        "label": "Insulin Level",
        "unit": "μU/mL",
        "min": 0, "max": 900, "default": 80,
        "description": "2-Hour serum insulin. High levels indicate insulin resistance",
    },
    "BMI": {
        "label": "Body Mass Index",
        "unit": "kg/m²",
        "min": 10.0, "max": 70.0, "default": 26.0,
        "description": "Weight/(Height²). Normal: 18.5–24.9, Overweight: 25–29.9, Obese: ≥30",
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree Function",
        "unit": "",
        "min": 0.05, "max": 2.50, "default": 0.47,
        "description": "Genetic diabetes likelihood score based on family history",
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "min": 18, "max": 100, "default": 33,
        "description": "Patient age in years",
    },
}

# ============================================
# Health Thresholds
# ============================================
GLUCOSE_THRESHOLDS = {
    "normal": (0, 100),
    "pre_diabetic": (100, 140),
    "diabetic": (140, 999),
}

BMI_THRESHOLDS = {
    "underweight": (0, 18.5),
    "normal": (18.5, 25.0),
    "overweight": (25.0, 30.0),
    "obese": (30.0, 999),
}

BP_THRESHOLDS = {
    "normal": (0, 80),
    "elevated": (80, 90),
    "high": (90, 999),
}

# Risk level classification based on prediction probability
RISK_LEVELS = {
    "Low": (0.0, 0.3),
    "Moderate": (0.3, 0.5),
    "High": (0.5, 0.7),
    "Very High": (0.7, 1.0),
}

RISK_COLORS = {
    "Low": "#00C853",
    "Moderate": "#FFD600",
    "High": "#FF6D00",
    "Very High": "#D50000",
}

# ============================================
# Model Training Configuration
# ============================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
