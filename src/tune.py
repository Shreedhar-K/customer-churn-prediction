import json
import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor


def tune_and_evaluate():
    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train, y_train = train_df.drop(columns=["Churn"]), train_df["Churn"]
    X_test, y_test = test_df.drop(columns=["Churn"]), test_df["Churn"]

    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Tune Logistic Regression
    print("Tuning Logistic Regression...")
    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    lr_grid = {"classifier__C": [0.01, 0.1, 1.0, 10.0]}
    lr_search = GridSearchCV(lr_pipe, lr_grid, cv=cv, scoring="roc_auc", n_jobs=1)
    lr_search.fit(X_train, y_train)

    # 2. Tune XGBoost
    print("Tuning XGBoost (15 randomized combinations)...")
    xgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    scale_pos_weight=neg_pos_ratio,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_params = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [2, 3, 4, 5],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions=xgb_params,
        n_iter=15,
        cv=cv,
        scoring="roc_auc",
        random_state=42,
        n_jobs=1,
    )
    xgb_search.fit(X_train, y_train)

    print(f"\nBest CV ROC-AUC (Logistic Regression): {lr_search.best_score_:.4f} | Params: {lr_search.best_params_}")
    print(f"Best CV ROC-AUC (XGBoost):             {xgb_search.best_score_:.4f} | Params: {xgb_search.best_params_}")

    # 3. Select Champion Model based strictly on CV score
    if xgb_search.best_score_ >= lr_search.best_score_:
        champion_name = "XGBoost (Tuned)"
        champion_pipeline = xgb_search.best_estimator_
        best_cv_auc = float(xgb_search.best_score_)
    else:
        champion_name = "Logistic Regression (Tuned)"
        champion_pipeline = lr_search.best_estimator_
        best_cv_auc = float(lr_search.best_score_)

    print(f"\n>>> Champion Selected: {champion_name} <<<")

    # 4. Final unbiased evaluation on the locked Test Set
    y_pred = champion_pipeline.predict(X_test)
    y_prob = champion_pipeline.predict_proba(X_test)[:, 1]

    test_metrics = {
        "champion_model": champion_name,
        "cv_roc_auc": round(best_cv_auc, 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "test_recall": round(float(recall_score(y_test, y_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred)), 4),
    }

    print("\n--- Final Locked Test Set Evaluation ---")
    for k, v in test_metrics.items():
        print(f"{k:18s}: {v}")

    print("\nConfusion Matrix (Rows=Actual [0,1], Cols=Predicted [0,1]):")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Stay (0)", "Churn (1)"]))

    # 5. Save production artifacts
    os.makedirs("models", exist_ok=True)
    joblib.dump(champion_pipeline, os.path.join("models", "churn_pipeline.joblib"))
    with open(os.path.join("models", "model_metadata.json"), "w") as f:
        json.dump(test_metrics, f, indent=4)

    print("Saved production pipeline to models/churn_pipeline.joblib")
    print("Saved model metadata to models/model_metadata.json")


if __name__ == "__main__":
    tune_and_evaluate()