import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    # Engineered domain features:
    "AvgMonthlySpend",
    "NumAddOnServices",
    "HasProtection",
    "IsNewCustomer",
    "IsAutoPay",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates leak-free, row-level domain features based on EDA insights."""

    def fit(self, X, y=None):
        # Stateless row-level transformation: nothing needs to be learned from data
        return self

    def transform(self, X):
        X = X.copy()

        # 1. Historical average monthly spend (safe against tenure == 0 or NaN TotalCharges)
        safe_total = X["TotalCharges"].fillna(X["MonthlyCharges"] * X["tenure"])
        X["AvgMonthlySpend"] = np.where(
            X["tenure"] > 0,
            safe_total / X["tenure"],
            X["MonthlyCharges"],
        )

        # 2. Ecosystem stickiness: total count of active add-on services
        addon_cols = [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
        X["NumAddOnServices"] = (X[addon_cols] == "Yes").sum(axis=1)

        # 3. Protection flag: has security OR tech support
        X["HasProtection"] = (
            (X["OnlineSecurity"] == "Yes") | (X["TechSupport"] == "Yes")
        ).astype(int)

        # 4. Early-tenure danger zone flag (0-6 months)
        X["IsNewCustomer"] = (X["tenure"] <= 6).astype(int)

        # 5. Automatic payment flag
        X["IsAutoPay"] = (
            X["PaymentMethod"]
            .astype(str)
            .str.contains("automatic", case=False, na=False)
            .astype(int)
        )

        return X


def build_preprocessor() -> Pipeline:
    """Builds the full preprocessing + feature engineering pipeline."""
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    full_preprocessor = Pipeline(
        steps=[
            ("feature_engineer", ChurnFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
    return full_preprocessor


if __name__ == "__main__":
    # Independent smoke test using ONLY train.csv (never touch test.csv here!)
    train_df = pd.read_csv("data/processed/train.csv")
    X_train = train_df.drop(columns=["Churn"])

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X_train)

    feature_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()
    print("Smoke test passed!")
    print(f"Input shape:       {X_train.shape}")
    print(f"Transformed shape: {X_transformed.shape}")
    print(f"Any NaNs left?:    {np.isnan(X_transformed).any()}")
    print(f"Sample features:   {list(feature_names[:8])}")