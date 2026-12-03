import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

# Ensure project root is importable regardless of how pytest is invoked
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api import app
from src.features import ChurnFeatureEngineer


def sample_customer_dict():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 171.0,
    }


def test_feature_engineer_new_customer_edge_case():
    """Verify tenure=0 & NaN TotalCharges produces zero NaNs and correct flags."""
    row = sample_customer_dict()
    row["tenure"] = 0
    row["TotalCharges"] = np.nan
    df = pd.DataFrame([row])

    transformed = ChurnFeatureEngineer().transform(df)
    assert transformed["IsNewCustomer"].iloc[0] == 1
    assert transformed["AvgMonthlySpend"].iloc[0] == row["MonthlyCharges"]
    assert transformed["IsAutoPay"].iloc[0] == 0
    assert not transformed["AvgMonthlySpend"].isna().any()


def test_saved_pipeline_prediction():
    """Verify serialized joblib pipeline loads and outputs valid probabilities."""
    pipeline = joblib.load(ROOT_DIR / "models" / "churn_pipeline.joblib")
    df = pd.DataFrame([sample_customer_dict()])
    prob = float(pipeline.predict_proba(df)[0, 1])
    assert 0.0 <= prob <= 1.0


def test_api_health_and_predict():
    """Verify FastAPI /health and /predict endpoints return 200 and valid keys."""
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"

    pred_resp = client.post("/predict", json=sample_customer_dict())
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert body["prediction"] in {"Churn", "Stay"}
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert len(body["top_drivers"]) == 3