import json
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Load production artifacts once at startup
MODEL_PATH = os.path.join("models", "churn_pipeline.joblib")
METADATA_PATH = os.path.join("models", "model_metadata.json")

pipeline = joblib.load(MODEL_PATH)
with open(METADATA_PATH, "r") as f:
    model_metadata = json.load(f)

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="End-to-end production ML API returning churn risk and per-customer SHAP drivers.",
    version="1.0.0",
)


class CustomerData(BaseModel):
    gender: str = Field(..., examples=["Female"])
    SeniorCitizen: int = Field(..., ge=0, le=1, examples=[0])
    Partner: str = Field(..., examples=["No"])
    Dependents: str = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, examples=[2])
    PhoneService: str = Field(..., examples=["Yes"])
    MultipleLines: str = Field(..., examples=["No"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., examples=["No"])
    OnlineBackup: str = Field(..., examples=["No"])
    DeviceProtection: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    StreamingTV: str = Field(..., examples=["Yes"])
    StreamingMovies: str = Field(..., examples=["No"])
    Contract: str = Field(..., examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0.0, examples=[85.5])
    TotalCharges: Optional[float] = Field(default=None, ge=0.0, examples=[171.0])


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_info": model_metadata}


@app.post("/predict")
def predict_churn(customer: CustomerData):
    # Convert validated Pydantic payload into a 1-row DataFrame
    input_df = pd.DataFrame([customer.model_dump()])
    input_df["TotalCharges"] = pd.to_numeric(input_df["TotalCharges"], errors="coerce")

    # 1. Predict probability & class using the full saved pipeline
    churn_prob = float(pipeline.predict_proba(input_df)[0, 1])
    prediction = "Churn" if churn_prob >= 0.50 else "Stay"

    if churn_prob >= 0.65:
        risk_tier = "High Risk"
    elif churn_prob >= 0.40:
        risk_tier = "Medium Risk"
    else:
        risk_tier = "Low Risk"

    # 2. Compute per-customer Top 3 SHAP drivers
    top_drivers = []
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]

    if hasattr(model, "get_booster"):
        X_trans = preprocessor.transform(input_df)
        raw_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()
        clean_names = [n.split("__", 1)[-1] for n in raw_names]

        dmatrix = xgb.DMatrix(X_trans, feature_names=clean_names)
        contribs = model.get_booster().predict(dmatrix, pred_contribs=True)[0, :-1]

        top_indices = np.argsort(np.abs(contribs))[::-1][:3]
        for idx in top_indices:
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