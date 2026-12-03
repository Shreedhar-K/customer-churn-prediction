# End-to-End Customer Churn Prediction & Retention System

An industry-grade machine learning system that predicts telecom customer churn, explains per-customer risk factors in real time using SHAP, and recommends targeted retention actions.

## Architecture
- **Data Pipeline (`src/data_prep.py`):** Leak-free 80/20 stratified train/test split & schema validation.
- **Feature Engineering (`src/features.py`):** Custom Scikit-Learn `TransformerMixin` (`AvgMonthlySpend`, `NumAddOnServices`, `HasProtection`, `IsNewCustomer`, `IsAutoPay`) bundled inside a `ColumnTransformer`.
- **Modeling & Tuning (`src/train.py`, `src/tune.py`):** 5-Fold Stratified CV comparing Logistic Regression, Random Forest, and cost-sensitive XGBoost.
- **Explainability (`src/explain.py`):** Global & local TreeSHAP driver analysis.
- **Serving (`app/api.py`, `app/streamlit_app.py`):** FastAPI REST service + interactive Streamlit Retention Dashboard.

## Locked Test Set Results (Champion: Tuned XGBoost)
- **Test ROC-AUC:** `0.8464`
- **Test Recall:** `80.5%` (caught 301 / 374 churners)
- **Test Precision:** `50.8%`
- **Test PR-AUC:** `0.6633`

## Run Locally
```bash
conda activate churn_env
# 1. Start FastAPI backend
uvicorn app.api:app --reload
# 2. Start Streamlit dashboard (in a second terminal)
streamlit run app/streamlit_app.py