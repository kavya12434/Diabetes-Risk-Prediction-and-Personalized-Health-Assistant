"""
DiaWise-AI Future Risk Simulator
==================================
Allows users to modify BMI, glucose, blood pressure, and activity levels
to predict future diabetes risk and see percentage improvement/deterioration.
"""

import numpy as np


def simulate_future_risk(model, scaler, feature_names, current_data, modified_values):
    """
    Simulates future diabetes risk by modifying specific patient values.

    Args:
        model: Trained classifier with predict_proba()
        scaler: Fitted StandardScaler
        feature_names: List of feature names in training order
        current_data: Dict of current patient feature values
        modified_values: Dict of features to modify (e.g., {"BMI": 25, "Glucose": 110})

    Returns:
        Dict with current risk, simulated risk, absolute & percentage change,
        and interpretation.
    """
    # Build current feature vector
    current_features = _build_feature_vector(current_data, feature_names)
    current_scaled = scaler.transform([current_features])
    current_prob = float(model.predict_proba(current_scaled)[0][1])

    # Build modified feature vector
    modified_data = current_data.copy()
    modified_data.update(modified_values)

    # Re-engineer features with new values
    modified_data = _reengineer_features(modified_data)

    modified_features = _build_feature_vector(modified_data, feature_names)
    modified_scaled = scaler.transform([modified_features])
    modified_prob = float(model.predict_proba(modified_scaled)[0][1])

    # Calculate changes
    absolute_change = modified_prob - current_prob
    if current_prob > 0:
        percentage_change = (absolute_change / current_prob) * 100
    else:
        percentage_change = 0.0

    # Determine interpretation
    if absolute_change < -0.05:
        interpretation = "improvement"
        message = "📉 Your diabetes risk would decrease significantly with these changes!"
    elif absolute_change < 0:
        interpretation = "slight_improvement"
        message = "📉 Your diabetes risk would decrease slightly."
    elif absolute_change > 0.05:
        interpretation = "deterioration"
        message = "📈 Warning: These changes would increase your diabetes risk!"
    elif absolute_change > 0:
        interpretation = "slight_deterioration"
        message = "📈 Your diabetes risk would increase slightly."
    else:
        interpretation = "no_change"
        message = "➡️ Your diabetes risk would remain roughly the same."

    return {
        "current_risk": round(current_prob * 100, 1),
        "simulated_risk": round(modified_prob * 100, 1),
        "absolute_change": round(absolute_change * 100, 1),
        "percentage_change": round(percentage_change, 1),
        "interpretation": interpretation,
        "message": message,
        "current_risk_level": _get_risk_level(current_prob),
        "simulated_risk_level": _get_risk_level(modified_prob),
        "changes_applied": modified_values,
    }


def simulate_multiple_scenarios(model, scaler, feature_names, current_data, scenarios):
    """
    Runs multiple what-if scenarios and returns comparison results.

    Args:
        model: Trained classifier
        scaler: Fitted StandardScaler
        feature_names: List of feature names
        current_data: Dict of current patient values
        scenarios: List of dicts, each with "name" and "changes" keys

    Returns:
        List of simulation results, one per scenario.
    """
    results = []
    for scenario in scenarios:
        result = simulate_future_risk(
            model, scaler, feature_names,
            current_data, scenario["changes"],
        )
        result["scenario_name"] = scenario["name"]
        results.append(result)

    # Sort by improvement (most improvement first)
    results.sort(key=lambda x: x["absolute_change"])
    return results


def get_preset_scenarios(current_data):
    """
    Returns a set of preset what-if scenarios relevant to the patient's profile.

    These are evidence-based health interventions.
    """
    scenarios = []

    # Scenario 1: Weight loss (reduce BMI by 2)
    current_bmi = current_data.get("BMI", 28)
    if current_bmi > 22:
        scenarios.append({
            "name": "🏃 Lose ~5 kg (BMI -2)",
            "changes": {"BMI": max(18.5, current_bmi - 2)},
        })

    # Scenario 2: Better glucose control
    current_glucose = current_data.get("Glucose", 120)
    if current_glucose > 100:
        scenarios.append({
            "name": "🥗 Improve diet (Glucose -20 mg/dL)",
            "changes": {"Glucose": max(70, current_glucose - 20)},
        })

    # Scenario 3: Blood pressure management
    current_bp = current_data.get("BloodPressure", 80)
    if current_bp > 75:
        scenarios.append({
            "name": "🧘 Reduce stress (BP -10 mmHg)",
            "changes": {"BloodPressure": max(60, current_bp - 10)},
        })

    # Scenario 4: Combined lifestyle change
    scenarios.append({
        "name": "✨ Full lifestyle makeover",
        "changes": {
            "BMI": max(18.5, current_bmi - 3),
            "Glucose": max(70, current_glucose - 30),
            "BloodPressure": max(60, current_bp - 10),
        },
    })

    # Scenario 5: Weight gain (worsening)
    scenarios.append({
        "name": "⚠️ Weight gain (+3 BMI)",
        "changes": {"BMI": min(50, current_bmi + 3)},
    })

    return scenarios


# ============================================
# Helper Functions
# ============================================
def _build_feature_vector(data, feature_names):
    """Builds an ordered feature vector from a data dict."""
    return [float(data.get(feat, 0)) for feat in feature_names]


def _reengineer_features(data):
    """Re-calculates engineered features after modifying base values."""
    data = data.copy()

    glucose = data.get("Glucose", 120)
    age = data.get("Age", 33)
    bmi = data.get("BMI", 26)
    insulin = data.get("Insulin", 80)
    bp = data.get("BloodPressure", 72)

    data["Glucose_Age_Interaction"] = glucose * age
    data["BMI_Age_Interaction"] = bmi * age
    data["Glucose_Insulin_Ratio"] = glucose / (insulin + 1)
    data["Insulin_Efficiency"] = insulin / (glucose + 1)
    data["High_Glucose"] = 1 if glucose > 140 else 0
    data["High_BMI"] = 1 if bmi >= 30 else 0
    data["High_BloodPressure"] = 1 if bp >= 90 else 0
    data["Risk_Score"] = data["High_Glucose"] + data["High_BMI"] + data["High_BloodPressure"]

    return data


def _get_risk_level(probability):
    """Maps prediction probability to risk level string."""
    if probability < 0.3:
        return "Low"
    elif probability < 0.5:
        return "Moderate"
    elif probability < 0.7:
        return "High"
    else:
        return "Very High"
