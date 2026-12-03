import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from src.features import build_preprocessor


def compare_models():
    train_df = pd.read_csv("data/processed/train.csv")
    X_train = train_df.drop(columns=["Churn"])
    y_train = train_df["Churn"]

    # Ratio of negative (0) to positive (1) class for XGBoost cost-sensitive weighting
    neg_pos_ratio = (y_train == 0).sum() / (y_train == 1).sum()

    # Candidate pipelines (each contains its own fresh preprocessor to prevent leakage!)
    models = {
        "LogReg (Baseline Balanced)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "LogReg (SMOTE inside CV)": ImbPipeline(
            steps=[
                *build_preprocessor().steps,
                ("smote", SMOTE(random_state=42)),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForest (Balanced)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", RandomForestClassifier(
                    n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
                )),
            ]
        ),
        "XGBoost (Weighted)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    scale_pos_weight=neg_pos_ratio,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                )),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "recall": "recall",
        "precision": "precision",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    results = []
    print("Running 5-Fold Stratified Cross-Validation across 4 models...\n")

    for name, pipe in models.items():
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        results.append(
            {
                "Model": name,
                "Recall": cv_scores["test_recall"].mean(),
                "Precision": cv_scores["test_precision"].mean(),
                "F1": cv_scores["test_f1"].mean(),
                "ROC-AUC": cv_scores["test_roc_auc"].mean(),
                "PR-AUC": cv_scores["test_pr_auc"].mean(),
            }
        )

    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("--- 5-Fold CV Comparison Results ---")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    compare_models()