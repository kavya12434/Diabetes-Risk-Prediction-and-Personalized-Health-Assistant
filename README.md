# 🩺 DiaWise-AI: Diabetes Risk Prediction & Personalized Health Assistant

A comprehensive, end-to-end AI/ML project that predicts diabetes risk using the Pima Indians Diabetes Dataset, provides personalized health recommendations, and features an interactive Streamlit dashboard with SHAP explainability and a future risk simulator.

---

## ✨ Features

### 🤖 Machine Learning Pipeline
- **4 Base Models**: Logistic Regression, Random Forest, XGBoost, SVM
- **Stacking Ensemble**: Combines all 4 models with a meta-learner
- **Hyperparameter Tuning**: GridSearchCV with 5-fold Stratified Cross-Validation
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix

### 🧠 Explainable AI (XAI)
- SHAP (SHapley Additive exPlanations) integration
- Global feature importance visualization
- Per-patient waterfall explanations
- Natural language interpretation of predictions

### 🥗 Personalized Health Recommendations
- **Diet Plans**: Meal-by-meal recommendations based on glucose, BMI, BP, and risk level
- **Exercise Plans**: Weekly schedules tailored by age, BMI, and health conditions
- **Calorie Calculator**: Harris-Benedict BMR with macro breakdown
- **Water Intake**: Personalized hydration recommendations

### 🔮 Future Risk Simulator
- What-if analysis: modify BMI, glucose, blood pressure
- Preset evidence-based intervention scenarios
- Percentage improvement/deterioration tracking


### 📊 Interactive Dashboard
- Professional dark-themed Streamlit UI
- Risk gauge meter with color zones
- Model comparison charts and ROC curves
- Responsive glassmorphism design

### 📄 PDF Report Generation
- Downloadable health assessment reports
- Includes risk score, factors, diet plan, exercise plan
- Professional formatting with ReportLab

---

## 📁 Project Structure

```
DiaWise-AI/
│
├── data/
│   ├── raw/                      # Raw Pima Indians dataset (auto-downloaded)
│   └── processed/                # Cleaned train/test splits
├── models/                       # Saved models, scaler, metrics
├── notebooks/                    # EDA notebooks (optional)
├── backend/
│   ├── __init__.py
│   ├── data_pipeline.py          # Data download, cleaning, feature engineering
│   ├── recommender.py            # Diet, exercise, calorie, water recommendations
│   └── risk_simulator.py         # Future risk what-if simulator
├── frontend/                     # Reserved for future web frontend
├── reports/                      # Generated PDF reports
├── utils/
│   ├── __init__.py
│   ├── constants.py              # Feature definitions, thresholds, config
│   └── pdf_generator.py          # ReportLab PDF generation
├── app.py                        # 🚀 Streamlit dashboard (main entry)
├── model_training.py             # ML training pipeline
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### 1. Clone / Navigate to the Project

```bash
cd "Diabetes Risk Prediction and Personalized Health Assistant"
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Models

```bash
python model_training.py
```

This will:
- Download the Pima Indians Diabetes Dataset automatically
- Preprocess and engineer features
- Train 4 base models + Stacking Ensemble
- Perform GridSearchCV hyperparameter tuning
- Save the best model and metrics

### 5. Launch the Dashboard

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---


## 📊 Dataset

**Pima Indians Diabetes Dataset** (National Institute of Diabetes and Digestive and Kidney Diseases)

- **768 samples**, 8 features + 1 target
- Binary classification: Diabetic (1) vs Non-diabetic (0)
- Features: Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age

---

## 🛠️ Technologies Used

| Category | Technologies |
|----------|-------------|
| **ML/AI** | Scikit-learn, XGBoost, SHAP |
| **Dashboard** | Streamlit, Plotly |
| **Data** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **PDF** | ReportLab |


---

## ⚠️ Disclaimer

This project is for **educational and informational purposes only**. It is **NOT a medical diagnostic tool**. The predictions are based on statistical models and may not accurately reflect your health status. Always consult a qualified healthcare professional for medical advice, diagnosis, and treatment.

---

## 📝 License

This project is open source and available for educational use.

---

## 🙏 Acknowledgments

- [Pima Indians Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) — UCI Machine Learning Repository
- [SHAP](https://github.com/shap/shap) — Explainable AI library
- [Streamlit](https://streamlit.io/) — Web app framework

