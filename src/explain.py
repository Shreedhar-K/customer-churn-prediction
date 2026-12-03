import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb


def explain_champion_model():
    # 1. Load the saved production pipeline and test data
    pipeline = joblib.load("models/churn_pipeline.joblib")
    test_df = pd.read_csv("data/processed/test.csv")
    X_test = test_df.drop(columns=["Churn"])

    # 2. Extract preprocessor and champion model from the pipeline
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_test)
    raw_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()
    clean_names = [name.split("__", 1)[-1] for name in raw_names]

    # 3. Compute exact TreeSHAP values (with native XGBoost fallback for version safety)
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif getattr(shap_values, "ndim", 2) == 3:
            shap_values = shap_values[:, :, 1]
    except Exception:
        booster = model.get_booster()
        dmatrix = xgb.DMatrix(X_transformed, feature_names=clean_names)
        # pred_contribs returns [feature contributions ..., bias] -> drop last bias column
        shap_values = booster.predict(dmatrix, pred_contribs=True)[:, :-1]

    # 4. Print Top 12 Global Churn Drivers by Mean |SHAP|
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"Feature": clean_names, "Mean_Abs_SHAP": mean_abs_shap})
        .sort_values(by="Mean_Abs_SHAP", ascending=False)
        .head(12)
    )

    print("--- Top 12 Global Churn Drivers (SHAP Importance) ---")
    print(importance_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 5. Save Beeswarm Summary Plot for stakeholders & our web dashboard
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_transformed, feature_names=clean_names, max_display=12, show=False)
    plt.title("Top 12 Global Churn Drivers (SHAP Beeswarm)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("models/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved SHAP summary plot to models/shap_summary.png")


if __name__ == "__main__":
    explain_champion_model()