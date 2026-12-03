import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
import xgboost as xgb

# Ensure project root is on sys.path so `src.features` imports work on any cloud host
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

API_URL = "http://127.0.0.1:8000/predict"
MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.joblib"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
SHAP_IMG_PATH = ROOT_DIR / "models" / "shap_summary.png"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")


@st.cache_resource
def load_local_artifacts():
    pipeline = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)
    return pipeline, metadata


def predict_standalone(payload: dict, pipeline):
    input_df = pd.DataFrame([payload])
    input_df["TotalCharges"] = pd.to_numeric(input_df["TotalCharges"], errors="coerce")

    churn_prob = float(pipeline.predict_proba(input_df)[0, 1])
    prediction = "Churn" if churn_prob >= 0.50 else "Stay"
    risk_tier = "High Risk" if churn_prob >= 0.65 else ("Medium Risk" if churn_prob >= 0.40 else "Low Risk")

    top_drivers = []
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]
    if hasattr(model, "get_booster"):
        X_trans = preprocessor.transform(input_df)
        raw_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()
        clean_names = [n.split("__", 1)[-1] for n in raw_names]
        dmatrix = xgb.DMatrix(X_trans, feature_names=clean_names)
        contribs = model.get_booster().predict(dmatrix, pred_contribs=True)[0, :-1]
        for idx in np.argsort(np.abs(contribs))[::-1][:3]:
            val = float(contribs[idx])
            top_drivers.append(
                {
                    "feature": clean_names[idx],
                    "shap_impact": round(val, 4),
                    "effect": "Increases Churn Risk" if val > 0 else "Decreases Churn Risk",
                }
            )

    return {
        "prediction": prediction,
        "churn_probability": round(churn_prob, 4),
        "risk_tier": risk_tier,
        "top_drivers": top_drivers,
    }


def get_prediction(payload: dict, pipeline):
    try:
        resp = requests.post(API_URL, json=payload, timeout=2)
        if resp.status_code == 200:
            return resp.json(), "FastAPI Backend (http://127.0.0.1:8000)"
    except requests.exceptions.RequestException:
        pass
    return predict_standalone(payload, pipeline), "Standalone Pipeline (Cloud/Direct Mode)"


pipeline, metadata = load_local_artifacts()

st.title("📊 Telco Customer Churn Prediction & Retention System")
st.markdown("Predict customer churn risk in real time, inspect **SHAP feature drivers**, and trigger targeted retention actions.")

tab1, tab2 = st.tabs(["🔮 Live Churn Predictor", "📈 Model Performance & Global Insights"])

with tab1:
    with st.form("churn_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("👤 Customer Profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Has Partner", ["No", "Yes"])
            dependents = st.selectbox("Has Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=2)

        with col2:
            st.subheader("📡 Services Subscribed")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        with col3:
            st.subheader("💳 Contract & Billing")
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=85.5, step=1.0)
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=15000.0, value=float(tenure * monthly_charges), step=10.0
            )

        submitted = st.form_submit_button("🔍 Predict Churn Risk", type="primary")

    if submitted:
        payload = {
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        result, mode_used = get_prediction(payload, pipeline)
        prob = result["churn_probability"]

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Prediction", result["prediction"])
        r2.metric("Churn Probability", f"{prob * 100:.1f}%")
        r3.metric("Risk Tier", result["risk_tier"])

        st.progress(min(max(prob, 0.0), 1.0))

        # Actionable Business Recommendation
        if result["risk_tier"] == "High Risk":
            st.error(
                "**Recommended Action:** High flight risk! Offer an immediate 1-year contract upgrade discount "
                "and bundle complimentary Online Security / Tech Support for 3 months."
            )
        elif result["risk_tier"] == "Medium Risk":
            st.warning(
                "**Recommended Action:** Moderate risk. Schedule a proactive check-in call and suggest "
                "enrolling in Auto-Pay for a small monthly loyalty credit."
            )
        else:
            st.success("**Recommended Action:** Low risk. Maintain standard service quality and loyalty perks.")

        st.subheader("🧠 Top 3 Factors Driving This Prediction (Local SHAP)")
        if result["top_drivers"]:
            st.dataframe(pd.DataFrame(result["top_drivers"]), hide_index=True)

        st.caption(f"Inference Source: {mode_used}")

with tab2:
    st.subheader("🏆 Production Model Scorecard (Locked Test Set)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Champion Model", metadata["champion_model"])
    m2.metric("Test ROC-AUC", metadata["test_roc_auc"])
    m3.metric("Test Recall", f"{metadata['test_recall'] * 100:.1f}%")
    m4.metric("Test Precision", f"{metadata['test_precision'] * 100:.1f}%")

    if SHAP_IMG_PATH.exists():
        st.subheader("🌍 Global Churn Drivers (SHAP Beeswarm)")
        st.image(str(SHAP_IMG_PATH))