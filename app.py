"""
DiaWise-AI — Streamlit Dashboard
===================================
Main entry point for the Diabetes Risk Prediction & Personalized Health Assistant.

Sections:
    1. 🏠 Diabetes Prediction — Input form + risk gauge
    2. 🧠 SHAP Explanation — Feature importance & per-patient analysis
    3. 🥗 Diet Plan — Personalized meal recommendations
    4. 🏃 Exercise Plan — Weekly activity schedule
    5. 🔮 Future Risk Simulator — What-if scenario analysis
    6. 💬 AI Health Chatbot — Gemini-powered Q&A
    7. 📊 Model Performance — Comparison metrics & ROC curves
    8. 📄 PDF Report — Downloadable health report

Run: streamlit run app.py
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("diawise_app.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("DiaWiseAI.App")




# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.constants import (
    MODELS_DIR, FEATURE_INFO, ORIGINAL_FEATURES,
    RISK_LEVELS, RISK_COLORS,
)
from backend.recommender import (
    generate_full_recommendations,
    get_risk_level,
)
from backend.risk_simulator import (
    simulate_future_risk,
    get_preset_scenarios,
    _reengineer_features,
    _build_feature_vector,
)

# PDF Report Generation disabled



# ============================================
# Page Configuration
# ============================================
st.set_page_config(
    page_title="DiaWise-AI | Diabetes Risk Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================
# Custom CSS (Dark Theme + Glassmorphism)
# ============================================
def inject_custom_css():
    st.markdown("""
    <style>
    /* ── Import Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global Styles ── */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 40%, #16213e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li,
    section[data-testid="stSidebar"] .stMarkdown label,
    section[data-testid="stSidebar"] .stRadio label {
        color: #e0e0ff !important;
    }

    /* ── Glass Card ── */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 16px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(108, 99, 255, 0.15);
    }

    /* ── Risk Badge ── */
    .risk-badge {
        display: inline-block;
        padding: 8px 24px;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }
    .risk-low { background: linear-gradient(135deg, #00C853, #69F0AE); color: #1a1a2e; }
    .risk-moderate { background: linear-gradient(135deg, #FFD600, #FFFF00); color: #1a1a2e; }
    .risk-high { background: linear-gradient(135deg, #FF6D00, #FF9100); color: white; }
    .risk-very-high { background: linear-gradient(135deg, #D50000, #FF1744); color: white; }

    /* ── Metric Card ── */
    .metric-card {
        background: linear-gradient(135deg, rgba(108, 99, 255, 0.15), rgba(108, 99, 255, 0.05));
        border: 1px solid rgba(108, 99, 255, 0.25);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #6c63ff;
    }
    /* ── Styled Containers ── */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.02) !important;
        backdrop-filter: blur(8px) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 14px !important;
        padding: 20px !important;
        margin-bottom: 10px !important;
    }
    
    .form-section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #48c6ef;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* ── Section Headers ── */
    .section-header {
        font-size: 1.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6c63ff, #48c6ef);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }

    /* ── Chat Messages ── */
    .chat-user {
        background: linear-gradient(135deg, #6c63ff, #5a52e0);
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
    }
    .chat-bot {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: #e0e0ff;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 85%;
    }

    /* ── Table Enhancement ── */
    .styled-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 12px;
        overflow: hidden;
    }

    /* ── Streamlit overrides ── */
    div[data-testid="stMetric"] {
        background: rgba(108, 99, 255, 0.08);
        border: 1px solid rgba(108, 99, 255, 0.2);
        border-radius: 12px;
        padding: 16px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
    }

    /* ── Footer ── */
    .footer {
        text-align: center;
        color: #666;
        font-size: 0.8rem;
        padding: 20px;
        margin-top: 40px;
        border-top: 1px solid rgba(255,255,255,0.1);
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================
# Load Model & Artifacts
# ============================================
@st.cache_resource
def load_model():
    """Loads the trained model, scaler, and feature names."""
    model_path = os.path.join(MODELS_DIR, "classifier.joblib")
    scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
    features_path = os.path.join(MODELS_DIR, "feature_names.joblib")
    impute_path = os.path.join(MODELS_DIR, "imputation_values.joblib")

    if not os.path.exists(model_path):
        return None, None, None, None

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)
    impute_values = joblib.load(impute_path) if os.path.exists(impute_path) else {}

    return model, scaler, feature_names, impute_values


@st.cache_data
def load_metrics():
    """Loads model comparison metrics JSON."""
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r") as f:
        return json.load(f)


# ============================================
# SHAP Explainability
# ============================================
@st.cache_resource
def get_shap_explainer(_model, _X_background):
    """Creates and caches a SHAP explainer."""
    import shap
    try:
        # Try TreeExplainer for tree-based models
        explainer = shap.TreeExplainer(_model)
    except Exception:
        try:
            # Fallback to KernelExplainer with a sample background
            background = shap.sample(_X_background, min(100, len(_X_background)))
            explainer = shap.KernelExplainer(_model.predict_proba, background)
        except Exception:
            return None
    return explainer


def compute_shap_values(explainer, features_scaled, feature_names):
    """Computes SHAP values for a single prediction."""
    import shap
    try:
        shap_values = explainer.shap_values(features_scaled)
        # For binary classification, take class 1 values
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        elif len(shap_values.shape) == 3:
            sv = shap_values[0, :, 1]
        else:
            sv = shap_values[0]

        # Create feature importance list
        feat_importance = [
            {"feature": name, "value": float(val)}
            for name, val in zip(feature_names, sv)
        ]
        feat_importance.sort(key=lambda x: abs(x["value"]), reverse=True)
        return sv, feat_importance
    except Exception as e:
        st.warning(f"SHAP computation warning: {str(e)}")
        return None, None


# ============================================
# Prediction Logic
# ============================================
def predict_diabetes(model, scaler, feature_names, patient_data, impute_values):
    """
    Runs prediction pipeline:
    1. Fill missing values with imputation values
    2. Engineer features
    3. Scale
    4. Predict
    """
    # Apply imputation for any zero/missing values
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        if patient_data.get(col, 0) == 0 and col in impute_values:
            patient_data[col] = impute_values[col]

    # Engineer features
    enriched = _reengineer_features(patient_data)

    # Build feature vector in training order
    features = _build_feature_vector(enriched, feature_names)
    features_scaled = scaler.transform([features])

    # Predict
    probability = float(model.predict_proba(features_scaled)[0][1])
    prediction = int(model.predict(features_scaled)[0])
    risk_level = get_risk_level(probability)

    return probability, prediction, risk_level, features_scaled, enriched


# ============================================
# Plotly Chart Builders
# ============================================
def create_risk_gauge(risk_probability):
    """Creates a Plotly gauge chart for the risk score."""
    risk_pct = round(risk_probability * 100, 1)

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk_pct,
        number={"suffix": "%", "font": {"size": 48, "color": "white"}},
        title={"text": "Diabetes Risk Score", "font": {"size": 18, "color": "#a0a0c0"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 2, "tickcolor": "#444",
                     "tickfont": {"color": "#888"}},
            "bar": {"color": "#6c63ff", "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 2,
            "bordercolor": "#333",
            "steps": [
                {"range": [0, 30], "color": "rgba(0, 200, 83, 0.3)"},
                {"range": [30, 50], "color": "rgba(255, 214, 0, 0.3)"},
                {"range": [50, 70], "color": "rgba(255, 109, 0, 0.3)"},
                {"range": [70, 100], "color": "rgba(213, 0, 0, 0.3)"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 4},
                "thickness": 0.8,
                "value": risk_pct,
            },
        },
    ))

    fig.update_layout(
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        margin=dict(t=60, b=20, l=40, r=40),
    )
    return fig


def create_shap_bar_chart(shap_features, top_n=10):
    """Creates a horizontal bar chart of SHAP feature importance."""
    if not shap_features:
        return None

    top = shap_features[:top_n]
    top.reverse()  # Reverse for horizontal bar (largest on top)

    features = [f["feature"] for f in top]
    values = [f["value"] for f in top]
    colors = ["#FF6D00" if v > 0 else "#00C853" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in values],
        textposition="auto",
        textfont={"color": "white", "size": 11},
    ))

    fig.update_layout(
        title={"text": "SHAP Feature Impact on Prediction",
               "font": {"size": 16, "color": "#e0e0ff"}},
        xaxis_title="SHAP Value (impact on risk)",
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#a0a0c0"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)", "zerolinecolor": "rgba(255,255,255,0.3)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.05)"},
        margin=dict(l=10, r=20, t=50, b=40),
    )
    return fig


def create_model_comparison_chart(metrics):
    """Creates a grouped bar chart comparing all models."""
    if not metrics:
        return None

    comparison = metrics.get("comparison", {})
    model_names = list(comparison.keys())
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    display_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    colors = ["#6c63ff", "#48c6ef", "#00C853", "#FFD600", "#FF6D00"]

    fig = go.Figure()
    for metric, display, color in zip(metric_names, display_names, colors):
        values = [comparison[m].get(metric, 0) for m in model_names]
        fig.add_trace(go.Bar(
            name=display,
            x=model_names,
            y=values,
            marker_color=color,
            text=[f"{v:.3f}" for v in values],
            textposition="auto",
            textfont={"size": 9},
        ))

    fig.update_layout(
        title={"text": "Model Performance Comparison",
               "font": {"size": 16, "color": "#e0e0ff"}},
        barmode="group",
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#a0a0c0"},
        xaxis={"gridcolor": "rgba(255,255,255,0.05)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)", "range": [0, 1]},
        legend={"orientation": "h", "y": -0.15},
        margin=dict(t=50, b=80),
    )
    return fig


def create_roc_curves_chart(metrics):
    """Creates overlaid ROC curves for all models."""
    if not metrics:
        return None

    roc_curves = metrics.get("roc_curves", {})
    colors = ["#6c63ff", "#48c6ef", "#00C853", "#FFD600", "#FF6D00"]
    comparison = metrics.get("comparison", {})

    fig = go.Figure()
    for i, (name, data) in enumerate(roc_curves.items()):
        auc = comparison.get(name, {}).get("roc_auc", 0)
        fig.add_trace(go.Scatter(
            x=data["fpr"],
            y=data["tpr"],
            name=f"{name} (AUC={auc:.3f})",
            line={"color": colors[i % len(colors)], "width": 2},
        ))

    # Diagonal reference line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name="Random (AUC=0.500)",
        line={"color": "rgba(255,255,255,0.3)", "dash": "dash", "width": 1},
    ))

    fig.update_layout(
        title={"text": "ROC Curves Comparison",
               "font": {"size": 16, "color": "#e0e0ff"}},
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#a0a0c0"},
        xaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        yaxis={"gridcolor": "rgba(255,255,255,0.1)"},
        legend={"bgcolor": "rgba(0,0,0,0.3)", "font": {"size": 10}},
        margin=dict(t=50, b=40),
    )
    return fig


def create_confusion_matrix_chart(metrics):
    """Creates a heatmap visualization of the confusion matrix."""
    if not metrics:
        return None

    cm = metrics.get("confusion_matrix", {})
    cm_array = [
        [cm.get("tn", 0), cm.get("fp", 0)],
        [cm.get("fn", 0), cm.get("tp", 0)],
    ]

    fig = go.Figure(go.Heatmap(
        z=cm_array,
        x=["Predicted Negative", "Predicted Positive"],
        y=["Actual Negative", "Actual Positive"],
        text=[[str(v) for v in row] for row in cm_array],
        texttemplate="%{text}",
        textfont={"size": 20, "color": "white"},
        colorscale=[[0, "#1a1a2e"], [1, "#6c63ff"]],
        showscale=False,
    ))

    fig.update_layout(
        title={"text": "Confusion Matrix (Best Model)",
               "font": {"size": 16, "color": "#e0e0ff"}},
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#a0a0c0"},
        xaxis={"side": "bottom"},
        margin=dict(t=50, b=40, l=10, r=10),
    )
    return fig


# ============================================
# Sidebar
# ============================================
def render_sidebar():
    """Renders the sidebar with navigation and branding."""
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 20px 0;">
            <h1 style="font-size: 2rem; margin: 0; background: linear-gradient(135deg, #6c63ff, #48c6ef);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                🩺 DiaWise-AI
            </h1>
            <p style="color: #8888aa; font-size: 0.85rem; margin-top: 4px;">
                Diabetes Risk Prediction &<br>Personalized Health Assistant
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        page = st.radio(
            "📍 Navigation",
            [
                "🏠 Prediction",
                "🧠 SHAP Explanation",
                "🥗 Diet Plan",
                "🏃 Exercise Plan",
                "🔮 Future Risk Simulator",
                "📊 Model Performance",
            ],
            index=0,
        )

    return page


# ============================================
# Page: Prediction
# ============================================
def page_prediction(model, scaler, feature_names, impute_values):
    """Renders the diabetes prediction form and risk gauge."""
    st.markdown('<p class="section-header">🏠 Diabetes Risk Prediction</p>',
                unsafe_allow_html=True)
    st.markdown("Enter your health parameters below to assess your diabetes risk.")

    if model is None:
        st.error("⚠️ Model not found! Please run `python model_training.py` first.")
        return

    # Gender selection (placed outside form to dynamically update UI)
    gender = st.selectbox(
        "⚧️ Patient Gender",
        ["Female", "Male"],
        index=0,
        help="Select patient's biological gender. Note: For males, Pregnancies input is hidden and automatically set to 0."
    )

    # Input form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            with st.container(border=True):
                st.markdown('<div class="form-section-title">📋 Patient Demographics & Vitals</div>', unsafe_allow_html=True)
                
                if gender == "Female":
                    pregnancies = st.number_input(
                        "🤰 Pregnancies",
                        min_value=0, max_value=20, value=1, step=1,
                        help=FEATURE_INFO["Pregnancies"]["description"],
                    )
                else:
                    pregnancies = 0
                
                age = st.number_input(
                    "🎂 Age (years)",
                    min_value=18, max_value=100, value=33, step=1,
                    help=FEATURE_INFO["Age"]["description"],
                )
                
                blood_pressure = st.number_input(
                    "💓 Blood Pressure (mm Hg)",
                    min_value=0.0, max_value=200.0, value=72.0, step=1.0,
                    help=FEATURE_INFO["BloodPressure"]["description"],
                )
                
                bmi = st.number_input(
                    "⚖️ BMI (kg/m²)",
                    min_value=10.0, max_value=70.0, value=26.0, step=0.1,
                    help=FEATURE_INFO["BMI"]["description"],
                )

        with col2:
            with st.container(border=True):
                st.markdown('<div class="form-section-title">🧪 Metabolic & Laboratory Diagnostics</div>', unsafe_allow_html=True)
                
                glucose = st.number_input(
                    "🩸 Glucose (mg/dL)",
                    min_value=0.0, max_value=300.0, value=120.0, step=1.0,
                    help=FEATURE_INFO["Glucose"]["description"],
                )
                
                insulin = st.number_input(
                    "💉 Insulin (μU/mL)",
                    min_value=0.0, max_value=900.0, value=80.0, step=1.0,
                    help=FEATURE_INFO["Insulin"]["description"],
                )
                
                skin_thickness = st.number_input(
                    "📏 Skin Thickness (mm)",
                    min_value=0.0, max_value=100.0, value=23.0, step=1.0,
                    help=FEATURE_INFO["SkinThickness"]["description"],
                )
                
                dpf = st.number_input(
                    "🧬 Diabetes Pedigree Function",
                    min_value=0.05, max_value=2.50, value=0.47, step=0.01,
                    help=FEATURE_INFO["DiabetesPedigreeFunction"]["description"],
                )

        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "🔍 Predict Diabetes Risk",
            use_container_width=True,
            type="primary",
        )

    if submitted:
        patient_data = {
            "Gender": gender,
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age,
        }

        with st.spinner("Analyzing your health data..."):
            probability, prediction, risk_level, features_scaled, enriched = \
                predict_diabetes(model, scaler, feature_names, patient_data, impute_values)

        # Store results in session state
        st.session_state["patient_data"] = patient_data
        st.session_state["risk_probability"] = probability
        st.session_state["risk_level"] = risk_level
        st.session_state["features_scaled"] = features_scaled
        st.session_state["enriched_data"] = enriched
        st.session_state["prediction_made"] = True

        # Clear previous prediction's recommendations/results to prevent mismatched data
        for key in ["shap_features", "diet_recs", "calorie_info", "water_info", "exercise_recs", "simulation_results"]:
            if key in st.session_state:
                del st.session_state[key]

        # Display results
        st.markdown("---")

        col_gauge, col_info = st.columns([3, 2])

        with col_gauge:
            fig = create_risk_gauge(probability)
            st.plotly_chart(fig, use_container_width=True)

        with col_info:
            # Risk badge
            badge_class = f"risk-{risk_level.lower().replace(' ', '-')}"
            st.markdown(f"""
            <div style="text-align: center; padding: 20px;">
                <span class="risk-badge {badge_class}">{risk_level} Risk</span>
                <div style="margin-top: 20px;">
                    <div class="metric-card">
                        <div class="metric-value">{round(probability * 100, 1)}%</div>
                        <div class="metric-label">Diabetes Probability</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if risk_level in ("High", "Very High"):
                st.warning(
                    "⚠️ Your risk level is elevated. Please consult a healthcare "
                    "professional for proper evaluation. Check the Diet and Exercise "
                    "plan sections for personalized recommendations."
                )
            elif risk_level == "Moderate":
                st.info(
                    "ℹ️ Your risk is moderate. Adopting healthy lifestyle changes "
                    "can significantly reduce your risk. Explore the recommendations."
                )
            else:
                st.success(
                    "✅ Your risk level is low. Keep maintaining a healthy lifestyle! "
                    "Regular check-ups are still recommended."
                )


# ============================================
# Page: SHAP Explanation
# ============================================
def page_shap(model, scaler, feature_names):
    """Renders SHAP explainability charts."""
    st.markdown('<p class="section-header">🧠 SHAP Explainability</p>',
                unsafe_allow_html=True)
    st.markdown("Understanding **why** the model made its prediction using "
                "SHAP (SHapley Additive exPlanations).")

    if not st.session_state.get("prediction_made"):
        st.info("👈 Please make a prediction first on the **Prediction** page.")
        return

    features_scaled = st.session_state["features_scaled"]

    with st.spinner("Computing SHAP explanations..."):
        # Load background data for SHAP
        from utils.constants import PROCESSED_TRAIN_PATH
        if os.path.exists(PROCESSED_TRAIN_PATH):
            train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
            X_bg = train_df.drop(columns=["Outcome"])
            X_bg_scaled = scaler.transform(X_bg)
        else:
            X_bg_scaled = features_scaled

        explainer = get_shap_explainer(model, X_bg_scaled)
        if explainer is None:
            st.error("Could not create SHAP explainer for this model type.")
            return

        shap_values, feat_importance = compute_shap_values(
            explainer, features_scaled, feature_names
        )

    if feat_importance is None:
        st.error("Could not compute SHAP values.")
        return

    # Store for PDF report
    st.session_state["shap_features"] = feat_importance

    col1, col2 = st.columns([3, 2])

    with col1:
        fig = create_shap_bar_chart(feat_importance)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 📋 Top Contributing Factors")
        for i, feat in enumerate(feat_importance[:6], 1):
            direction = "🔴 Increases" if feat["value"] > 0 else "🟢 Decreases"
            impact = abs(feat["value"])
            st.markdown(f"""
            **{i}. {feat['feature']}**
            - Impact: `{impact:.4f}` — {direction} risk
            """)

    # Natural language explanation
    st.markdown("---")
    st.markdown("#### 💬 Explanation in Plain Language")

    risk_level = st.session_state.get("risk_level", "Unknown")
    risk_prob = st.session_state.get("risk_probability", 0)
    top_increase = [f for f in feat_importance if f["value"] > 0][:3]
    top_decrease = [f for f in feat_importance if f["value"] < 0][:3]

    explanation = f"The model predicted a **{risk_level}** risk "
    explanation += f"({round(risk_prob * 100, 1)}% probability). "

    if top_increase:
        factors = ", ".join([f"**{f['feature']}**" for f in top_increase])
        explanation += f"The main factors _increasing_ your risk are: {factors}. "

    if top_decrease:
        factors = ", ".join([f"**{f['feature']}**" for f in top_decrease])
        explanation += f"Factors _decreasing_ your risk include: {factors}."

    st.markdown(explanation)
    st.caption("💡 *SHAP values show each feature's contribution to the prediction. "
               "Positive values push toward higher risk; negative values toward lower risk.*")


# ============================================
# Page: Diet Plan
# ============================================
def page_diet():
    """Renders personalized diet recommendations."""
    st.markdown('<p class="section-header">🥗 Personalized Diet Plan</p>',
                unsafe_allow_html=True)

    if not st.session_state.get("prediction_made"):
        st.info("👈 Please make a prediction first on the **Prediction** page.")
        return

    patient_data = st.session_state["patient_data"]
    risk_prob = st.session_state["risk_probability"]

    recs = generate_full_recommendations(patient_data, risk_prob)
    diet = recs["diet"]
    calories = recs["calories"]
    water = recs["water"]

    # Store for PDF
    st.session_state["diet_recs"] = diet
    st.session_state["calorie_info"] = calories
    st.session_state["water_info"] = water

    # Diet focus
    st.info(f"🎯 **Diet Focus:** {diet['diet_focus']}")

    # Calorie & Water row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🔥 Daily Calories", f"{calories['recommended_intake']} kcal")
    with col2:
        st.metric("🥖 Carbs", f"{calories['macros']['carbohydrates']['grams']}g")
    with col3:
        st.metric("🥩 Protein", f"{calories['macros']['protein']['grams']}g")
    with col4:
        st.metric("💧 Water", f"{water['liters']}L ({water['glasses']} glasses)")

    st.markdown("---")

    # Meal plan tabs
    tab_meals, tab_foods, tab_advice = st.tabs(
        ["🍽️ Meal Plan", "✅ Foods Guide", "💡 Special Advice"]
    )

    with tab_meals:
        meals = diet.get("meals", {})
        meal_labels = {
            "breakfast": "🌅 Breakfast",
            "mid_morning_snack": "🍎 Mid-Morning Snack",
            "lunch": "☀️ Lunch",
            "evening_snack": "🌆 Evening Snack",
            "dinner": "🌙 Dinner",
        }
        for key, label in meal_labels.items():
            items = meals.get(key, [])
            if items:
                st.markdown(f"##### {label}")
                for item in items:
                    st.markdown(f"- {item}")
                st.markdown("")

    with tab_foods:
        col_eat, col_avoid = st.columns(2)
        with col_eat:
            st.markdown("##### ✅ Foods to Eat")
            for food in diet.get("foods_to_eat", []):
                st.markdown(f"- {food}")
        with col_avoid:
            st.markdown("##### ❌ Foods to Avoid")
            for food in diet.get("foods_to_avoid", []):
                st.markdown(f"- {food}")

    with tab_advice:
        advice = diet.get("special_advice", [])
        if advice:
            for item in advice:
                st.markdown(f"- {item}")
        else:
            st.success("No special dietary concerns identified! Maintain your current healthy habits.")

        st.markdown("---")
        st.markdown("##### 💧 Hydration Tips")
        for tip in water.get("tips", []):
            st.markdown(f"- {tip}")


# ============================================
# Page: Exercise Plan
# ============================================
def page_exercise():
    """Renders personalized exercise recommendations."""
    st.markdown('<p class="section-header">🏃 Personalized Exercise Plan</p>',
                unsafe_allow_html=True)

    if not st.session_state.get("prediction_made"):
        st.info("👈 Please make a prediction first on the **Prediction** page.")
        return

    patient_data = st.session_state["patient_data"]
    risk_prob = st.session_state["risk_probability"]

    recs = generate_full_recommendations(patient_data, risk_prob)
    exercise = recs["exercise"]

    # Store for PDF
    st.session_state["exercise_recs"] = exercise

    # Header metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🎯 Goal", exercise["exercise_goal"][:50] + "...")
    with col2:
        st.metric("⏱️ Weekly Target", exercise["weekly_target"])
    with col3:
        st.metric("🔥 Est. Weekly Burn", f"{exercise['estimated_weekly_burn']} kcal")

    st.markdown("---")

    tab_schedule, tab_activities, tab_precautions = st.tabs(
        ["📅 Weekly Schedule", "🏋️ Activities", "⚠️ Precautions"]
    )

    with tab_schedule:
        schedule = exercise.get("weekly_schedule", {})
        if schedule:
            schedule_df = pd.DataFrame(
                list(schedule.items()),
                columns=["Day", "Activity"],
            )
            st.dataframe(
                schedule_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Day": st.column_config.TextColumn("📅 Day", width="small"),
                    "Activity": st.column_config.TextColumn("🏋️ Activity"),
                },
            )

    with tab_activities:
        activities = exercise.get("activities", [])
        for activity in activities:
            with st.container():
                cols = st.columns([3, 1, 1, 1, 1])
                cols[0].markdown(f"**{activity['name']}**")
                cols[1].markdown(f"⏱️ {activity['duration']}")
                cols[2].markdown(f"💪 {activity['intensity']}")
                cols[3].markdown(f"🔥 {activity['calories_per_session']} kcal")
                cols[4].markdown(f"📅 {activity['frequency']}")
                st.markdown("---")

    with tab_precautions:
        precautions = exercise.get("precautions", [])
        if precautions:
            for p in precautions:
                st.warning(p)
        else:
            st.success("No special exercise precautions needed. Stay active and listen to your body!")


# ============================================
# Page: Future Risk Simulator
# ============================================
def page_simulator(model, scaler, feature_names):
    """Renders the future risk what-if simulator."""
    st.markdown('<p class="section-header">🔮 Future Risk Simulator</p>',
                unsafe_allow_html=True)
    st.markdown("Explore how lifestyle changes could affect your diabetes risk.")

    if not st.session_state.get("prediction_made"):
        st.info("👈 Please make a prediction first on the **Prediction** page.")
        return

    patient_data = st.session_state["enriched_data"]
    current_prob = st.session_state["risk_probability"]

    st.markdown(f"**Current Risk:** {round(current_prob * 100, 1)}% "
                f"({st.session_state['risk_level']})")

    st.markdown("---")

    tab_custom, tab_preset = st.tabs(["🎛️ Custom Simulation", "⚡ Preset Scenarios"])

    with tab_custom:
        st.markdown("##### Adjust parameters to see how your risk changes:")
        col1, col2, col3 = st.columns(3)

        current_bmi = float(st.session_state["patient_data"].get("BMI", 26))
        current_glucose = float(st.session_state["patient_data"].get("Glucose", 120))
        current_bp = float(st.session_state["patient_data"].get("BloodPressure", 72))

        with col1:
            new_bmi = st.slider(
                "⚖️ BMI",
                min_value=15.0, max_value=50.0,
                value=current_bmi, step=0.5,
                help=f"Current: {current_bmi}",
            )
        with col2:
            new_glucose = st.slider(
                "🩸 Glucose (mg/dL)",
                min_value=50.0, max_value=250.0,
                value=current_glucose, step=5.0,
                help=f"Current: {current_glucose}",
            )
        with col3:
            new_bp = st.slider(
                "💓 Blood Pressure (mm Hg)",
                min_value=40.0, max_value=150.0,
                value=current_bp, step=2.0,
                help=f"Current: {current_bp}",
            )

        if st.button("🔮 Simulate Risk", type="primary", use_container_width=True):
            modified = {}
            if new_bmi != current_bmi:
                modified["BMI"] = new_bmi
            if new_glucose != current_glucose:
                modified["Glucose"] = new_glucose
            if new_bp != current_bp:
                modified["BloodPressure"] = new_bp

            if not modified:
                st.warning("Please adjust at least one parameter to simulate.")
            else:
                result = simulate_future_risk(
                    model, scaler, feature_names,
                    patient_data, modified,
                )

                # Display results
                col_curr, col_arrow, col_sim = st.columns([2, 1, 2])
                with col_curr:
                    st.metric("Current Risk", f"{result['current_risk']}%",
                              help=result["current_risk_level"])
                with col_arrow:
                    delta = result["absolute_change"]
                    arrow = "📉" if delta < 0 else "📈" if delta > 0 else "➡️"
                    st.markdown(f"""
                    <div style="text-align: center; padding: 20px;">
                        <div style="font-size: 2rem;">{arrow}</div>
                        <div style="font-size: 1.2rem; font-weight: 700;
                            color: {'#00C853' if delta < 0 else '#FF6D00' if delta > 0 else '#888'};">
                            {'+' if delta > 0 else ''}{delta}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                with col_sim:
                    st.metric("Simulated Risk", f"{result['simulated_risk']}%",
                              help=result["simulated_risk_level"])

                st.markdown(f"**{result['message']}**")

    with tab_preset:
        st.markdown("##### Quick scenarios based on common lifestyle interventions:")
        raw_patient = st.session_state["patient_data"].copy()
        raw_patient.update(patient_data)
        scenarios = get_preset_scenarios(raw_patient)

        results = []
        for scenario in scenarios:
            result = simulate_future_risk(
                model, scaler, feature_names,
                patient_data, scenario["changes"],
            )
            result["scenario_name"] = scenario["name"]
            results.append(result)

        # Store for PDF
        st.session_state["simulation_results"] = results

        # Display as cards
        for r in results:
            delta = r["absolute_change"]
            color = "#00C853" if delta < 0 else "#FF6D00" if delta > 0 else "#888"
            icon = "📉" if delta < 0 else "📈" if delta > 0 else "➡️"

            st.markdown(f"""
            <div class="glass-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <strong>{r['scenario_name']}</strong><br>
                        <span style="color: #888; font-size: 0.85rem;">
                            {r['current_risk']}% → {r['simulated_risk']}%
                        </span>
                    </div>
                    <div style="text-align: right;">
                        <span style="font-size: 1.5rem;">{icon}</span>
                        <span style="font-size: 1.2rem; font-weight: 700; color: {color};">
                            {'+' if delta > 0 else ''}{delta}%
                        </span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)





# ============================================
# Page: Model Performance
# ============================================
def page_model_performance():
    """Renders model comparison metrics and charts."""
    st.markdown('<p class="section-header">📊 Model Performance</p>',
                unsafe_allow_html=True)

    metrics = load_metrics()
    if not metrics:
        st.error("⚠️ Metrics not found! Please run `python model_training.py` first.")
        return

    # Best model badge
    best_name = metrics.get("best_model_name", "Unknown")
    best_metrics = metrics.get("best_metrics", {})
    st.success(f"🏆 **Best Model: {best_name}** — ROC-AUC: {best_metrics.get('roc_auc', 0):.4f}")

    # Metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{best_metrics.get('accuracy', 0):.4f}")
    col2.metric("Precision", f"{best_metrics.get('precision', 0):.4f}")
    col3.metric("Recall", f"{best_metrics.get('recall', 0):.4f}")
    col4.metric("F1-Score", f"{best_metrics.get('f1_score', 0):.4f}")
    col5.metric("ROC-AUC", f"{best_metrics.get('roc_auc', 0):.4f}")

    st.markdown("---")

    # Charts
    tab_comparison, tab_roc, tab_cm = st.tabs(
        ["📊 Model Comparison", "📈 ROC Curves", "🔢 Confusion Matrix"]
    )

    with tab_comparison:
        fig = create_model_comparison_chart(metrics)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

        # Comparison table
        comparison = metrics.get("comparison", {})
        if comparison:
            st.markdown("##### Detailed Metrics")
            comp_df = pd.DataFrame(comparison).T
            comp_df.index.name = "Model"
            comp_df.columns = [c.replace("_", " ").title() for c in comp_df.columns]
            st.dataframe(
                comp_df.style.format("{:.4f}").highlight_max(axis=0, color="#6c63ff33"),
                use_container_width=True,
            )

    with tab_roc:
        fig = create_roc_curves_chart(metrics)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

    with tab_cm:
        fig = create_confusion_matrix_chart(metrics)
        if fig:
            st.plotly_chart(fig, use_container_width=True)

        cm = metrics.get("confusion_matrix", {})
        st.markdown(f"""
        **Confusion Matrix Breakdown:**
        - True Negatives (correctly predicted non-diabetic): **{cm.get('tn', 0)}**
        - True Positives (correctly predicted diabetic): **{cm.get('tp', 0)}**
        - False Positives (incorrectly predicted diabetic): **{cm.get('fp', 0)}**
        - False Negatives (missed diabetic cases): **{cm.get('fn', 0)}**
        """)


# ============================================
# Main App
# ============================================
def main():
    inject_custom_css()
    page = render_sidebar()

    # Load model
    model, scaler, feature_names, impute_values = load_model()

    # Route to selected page
    if "Prediction" in page:
        page_prediction(model, scaler, feature_names, impute_values)
    elif "SHAP" in page:
        page_shap(model, scaler, feature_names)
    elif "Diet" in page:
        page_diet()
    elif "Exercise" in page:
        page_exercise()
    elif "Simulator" in page:
        page_simulator(model, scaler, feature_names)

    elif "Model" in page:
        page_model_performance()

    # Footer
    st.markdown("""
    <div class="footer">
        <p>DiaWise AI © 2026</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
