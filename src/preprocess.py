from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_PATH = Path("data/raw/telco_churn.csv")
PROCESSED_PATH = Path("data/processed/telco_churn_clean.csv")

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Fix TotalCharges blank strings for tenure == 0 customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Encode target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # Drop non-predictive ID
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Feature engineering
    df["avg_monthly_spend"] = (df["TotalCharges"] / (df["tenure"] + 1)).round(2)
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["is_auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)

    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )


def print_eda_summary(df: pd.DataFrame) -> None:
    print("\n--- Cleaned Data & Key Churn Drivers ---")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns | Missing values: {df.isna().sum().sum()}")
    print("\nChurn Rate by Contract:")
    print(df.groupby("Contract")["Churn"].mean().mul(100).round(2).astype(str) + "%")
    print("\nChurn Rate by InternetService:")
    print(df.groupby("InternetService")["Churn"].mean().mul(100).round(2).astype(str) + "%")


if __name__ == "__main__":
    raw_df = pd.read_csv(RAW_PATH)
    clean_df = clean_and_engineer(raw_df)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved cleaned dataset to {PROCESSED_PATH}")
    print_eda_summary(clean_df)
