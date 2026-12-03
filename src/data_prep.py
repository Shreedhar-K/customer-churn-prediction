import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
PROCESSED_DIR = os.path.join("data", "processed")


def load_and_split_data(test_size: float = 0.2, random_state: int = 42):
    """Loads raw data, applies deterministic schema fixes, and creates a stratified train/test split."""
    df = pd.read_csv(RAW_DATA_PATH)

    # 1. Drop identifier column (no predictive signal, prevents memorization)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # 2. Row-level schema fix: convert whitespace strings in TotalCharges to NaN
    # (Statistical imputation will happen inside the sklearn Pipeline later to prevent data leakage)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 3. Convert target variable to binary (1 = Churn, 0 = Stay)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # 4. Stratified 80/20 Train-Test Split BEFORE any statistical transformations
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["Churn"],
    )

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"Saved train set: {train_df.shape} | Churn rate: {train_df['Churn'].mean():.4f}")
    print(f"Saved test set:  {test_df.shape} | Churn rate: {test_df['Churn'].mean():.4f}")


if __name__ == "__main__":
    load_and_split_data()