"""
DiaWise-AI Model Training Pipeline
=====================================
Trains 4 base ML models + a Stacking Ensemble with hyperparameter tuning.

Models:
    1. Logistic Regression
    2. Random Forest
    3. XGBoost
    4. Support Vector Machine (SVM)
    5. Stacking Ensemble (meta-learner: Logistic Regression)

Pipeline Steps:
    1. Load processed data
    2. Scale features (StandardScaler)
    3. Train base models with defaults → baseline comparison
    4. GridSearchCV with StratifiedKFold on each model
    5. Build Stacking Ensemble from tuned models
    6. Evaluate all models and save the best one
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
)
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# Suppress convergence and future warnings during grid search
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.constants import (
    MODELS_DIR, PROCESSED_TRAIN_PATH, PROCESSED_TEST_PATH,
    RANDOM_STATE, CV_FOLDS,
)
from backend.data_pipeline import load_raw_data, preprocess_and_split


# ============================================
# Data Loading
# ============================================
def load_processed_data():
    """
    Loads preprocessed train/test CSVs.
    Automatically runs the data pipeline if processed files don't exist.
    """
    if not os.path.exists(PROCESSED_TRAIN_PATH) or not os.path.exists(PROCESSED_TEST_PATH):
        print("⚠️  Processed data not found. Running data pipeline first...\n")
        df = load_raw_data()
        preprocess_and_split(df)

    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    X_train = train_df.drop(columns=["Outcome"])
    y_train = train_df["Outcome"]
    X_test = test_df.drop(columns=["Outcome"])
    y_test = test_df["Outcome"]

    return X_train, y_train, X_test, y_test


# ============================================
# Model Evaluation
# ============================================
def evaluate_model(model, X_test, y_test):
    """Computes all evaluation metrics for a trained model."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds)),
        "f1_score": float(f1_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
    }


# ============================================
# Baseline Training (no tuning)
# ============================================
def train_baseline_models(X_train, y_train, X_test, y_test):
    """Trains all 4 base models with default hyperparameters."""
    models = {
        "Logistic Regression": LogisticRegression(
            random_state=RANDOM_STATE, max_iter=1000
        ),
        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE, n_estimators=100
        ),
        "XGBoost": XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="logloss",
            use_label_encoder=False, verbosity=0,
        ),
        "SVM": SVC(
            random_state=RANDOM_STATE, probability=True
        ),
    }

    print("\n" + "=" * 65)
    print("📋 BASELINE MODEL COMPARISON (Default Hyperparameters)")
    print("=" * 65)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1':>10} {'ROC-AUC':>10}")
    print("-" * 65)

    trained = {}
    baseline_metrics = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        trained[name] = model
        baseline_metrics[name] = metrics
        print(f"{name:<25} {metrics['accuracy']:>10.4f} "
              f"{metrics['f1_score']:>10.4f} {metrics['roc_auc']:>10.4f}")

    return trained, baseline_metrics


# ============================================
# Hyperparameter Tuning
# ============================================
def tune_models(X_train, y_train, X_test, y_test):
    """
    Applies GridSearchCV to all 4 models with StratifiedKFold.
    Returns tuned models and their test-set metrics.
    """
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Define parameter grids for each model
    param_grids = {
        "Logistic Regression": {
            "model": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            "params": {
                "C": [0.01, 0.1, 1, 10],
                "penalty": ["l2"],
                "solver": ["lbfgs", "liblinear"],
            },
        },
        "Random Forest": {
            "model": RandomForestClassifier(random_state=RANDOM_STATE),
            "params": {
                "n_estimators": [100, 200],
                "max_depth": [None, 5, 10],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            },
        },
        "XGBoost": {
            "model": XGBClassifier(
                random_state=RANDOM_STATE, eval_metric="logloss",
                use_label_encoder=False, verbosity=0,
            ),
            "params": {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 1.0],
            },
        },
        "SVM": {
            "model": SVC(random_state=RANDOM_STATE, probability=True),
            "params": {
                "C": [0.1, 1, 10],
                "gamma": ["scale", "auto"],
                "kernel": ["rbf", "linear"],
            },
        },
    }

    print("\n" + "=" * 65)
    print("🔧 HYPERPARAMETER TUNING (GridSearchCV, 5-Fold Stratified)")
    print("=" * 65)

    tuned_models = {}
    tuned_metrics = {}

    for name, config in param_grids.items():
        print(f"\n🔍 Tuning {name}...")
        grid = GridSearchCV(
            config["model"],
            config["params"],
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        metrics = evaluate_model(best_model, X_test, y_test)

        tuned_models[name] = best_model
        tuned_metrics[name] = metrics

        print(f"   Best params: {grid.best_params_}")
        print(f"   CV ROC-AUC: {grid.best_score_:.4f} → "
              f"Test ROC-AUC: {metrics['roc_auc']:.4f}")

    return tuned_models, tuned_metrics


# ============================================
# Stacking Ensemble
# ============================================
def build_stacking_ensemble(tuned_models, X_train, y_train, X_test, y_test):
    """
    Builds a Stacking Ensemble using all 4 tuned models as base estimators
    with Logistic Regression as the meta-learner.
    """
    print("\n" + "=" * 65)
    print("🏗️  BUILDING STACKING ENSEMBLE")
    print("=" * 65)

    estimators = [
        ("lr", tuned_models["Logistic Regression"]),
        ("rf", tuned_models["Random Forest"]),
        ("xgb", tuned_models["XGBoost"]),
        ("svm", tuned_models["SVM"]),
    ]

    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        cv=CV_FOLDS,
        stack_method="predict_proba",
        n_jobs=-1,
    )

    print("   Training stacking ensemble...")
    stacking.fit(X_train, y_train)
    metrics = evaluate_model(stacking, X_test, y_test)

    print(f"   Stacking Ensemble → ROC-AUC: {metrics['roc_auc']:.4f}, "
          f"F1: {metrics['f1_score']:.4f}")

    return stacking, metrics


# ============================================
# Final Comparison & Saving
# ============================================
def compare_and_save(all_models, all_metrics, scaler, feature_names, X_test, y_test):
    """
    Prints final comparison table, selects best model by ROC-AUC,
    and saves all artifacts.
    """
    print("\n" + "=" * 65)
    print("🏆 FINAL MODEL COMPARISON")
    print("=" * 65)
    print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} "
          f"{'Recall':>10} {'F1':>10} {'ROC-AUC':>10}")
    print("-" * 75)

    for name in all_metrics:
        m = all_metrics[name]
        print(f"{name:<25} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1_score']:>10.4f} {m['roc_auc']:>10.4f}")

    # Select the best model by ROC-AUC
    best_name = max(all_metrics, key=lambda k: all_metrics[k]["roc_auc"])
    best_model = all_models[best_name]
    print(f"\n🥇 Best Model: {best_name} (ROC-AUC: {all_metrics[best_name]['roc_auc']:.4f})")

    # Save model artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)

    model_path = os.path.join(MODELS_DIR, "classifier.joblib")
    scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
    features_path = os.path.join(MODELS_DIR, "feature_names.joblib")

    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(feature_names, features_path)

    print(f"\n💾 Saved artifacts:")
    print(f"   Model   → {model_path}")
    print(f"   Scaler  → {scaler_path}")
    print(f"   Features → {features_path}")

    # Build detailed metrics JSON for dashboard
    preds = best_model.predict(X_test)
    probs = best_model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, preds)
    fpr, tpr, _ = roc_curve(y_test, probs)

    # Feature importance
    feat_imp = _get_feature_importance(best_model, feature_names, X_test, y_test)

    # ROC curves for all models
    roc_curves = {}
    for name, model in all_models.items():
        m_probs = model.predict_proba(X_test)[:, 1]
        m_fpr, m_tpr, _ = roc_curve(y_test, m_probs)
        roc_curves[name] = {
            "fpr": [float(x) for x in m_fpr],
            "tpr": [float(x) for x in m_tpr],
        }

    metrics_dict = {
        "best_model_name": best_name,
        "best_metrics": all_metrics[best_name],
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "roc_curves": roc_curves,
        "feature_importances": feat_imp,
        "comparison": all_metrics,
    }

    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"   Metrics → {metrics_path}")

    return best_model, best_name


def _get_feature_importance(model, feature_names, X_test, y_test):
    """Extracts feature importance from any model type."""
    # For stacking/ensemble models, try to get from underlying estimator
    actual_model = model
    if hasattr(model, "final_estimator_"):
        # Stacking: use permutation importance on the full ensemble
        pass

    if hasattr(actual_model, "feature_importances_"):
        importances = actual_model.feature_importances_
    elif hasattr(actual_model, "coef_"):
        importances = np.abs(actual_model.coef_[0])
    else:
        # Fallback: permutation importance
        from sklearn.inspection import permutation_importance
        result = permutation_importance(
            model, X_test, y_test,
            n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1,
        )
        importances = result.importances_mean

    return [
        {"feature": name, "importance": float(imp)}
        for name, imp in sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True,
        )
    ]


# ============================================
# Main Entry Point
# ============================================
def main():
    """Orchestrates the full model training pipeline."""
    print("\n" + "🔬 " * 20)
    print("  DiaWise-AI Model Training Pipeline")
    print("🔬 " * 20)

    # Step 1: Load data
    print("\n📂 Loading processed data...")
    X_train, y_train, X_test, y_test = load_processed_data()
    feature_names = X_train.columns.tolist()
    print(f"   Features: {len(feature_names)}")
    print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # Step 2: Feature scaling
    print("\n📏 Scaling features (StandardScaler)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Step 3: Baseline training
    baseline_models, baseline_metrics = train_baseline_models(
        X_train_scaled, y_train, X_test_scaled, y_test
    )

    # Step 4: Hyperparameter tuning
    tuned_models, tuned_metrics = tune_models(
        X_train_scaled, y_train, X_test_scaled, y_test
    )

    # Step 5: Stacking ensemble
    stacking_model, stacking_metrics = build_stacking_ensemble(
        tuned_models, X_train_scaled, y_train, X_test_scaled, y_test
    )

    # Combine all tuned models + stacking for final comparison
    all_models = {**tuned_models, "Stacking Ensemble": stacking_model}
    all_metrics = {**tuned_metrics, "Stacking Ensemble": stacking_metrics}

    # Step 6: Compare and save best
    best_model, best_name = compare_and_save(
        all_models, all_metrics, scaler, feature_names,
        X_test_scaled, y_test,
    )

    print("\n" + "✅ " * 20)
    print("  Training pipeline complete!")
    print("✅ " * 20 + "\n")


if __name__ == "__main__":
    main()
