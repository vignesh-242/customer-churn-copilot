from pathlib import Path
import pandas as pd
import requests

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_DATA_PATH = Path("data/raw/telco_churn.csv")


def download_data(url: str = DATA_URL, output_path: Path = RAW_DATA_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not output_path.exists():
        print(f"Downloading dataset to {output_path}...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        output_path.write_bytes(response.content)
        print("Download complete.")
    else:
        print(f"Using existing dataset at {output_path}.")
    return output_path


def validate_raw_data(df: pd.DataFrame) -> None:
    print("\n--- Ingestion Validation Report ---")
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Duplicate customerIDs: {df['customerID'].duplicated().sum()}")
    print(f"TotalCharges dtype: {df['TotalCharges'].dtype}")
    print("\nChurn Distribution:")
    print(df["Churn"].value_counts(normalize=True).mul(100).round(2).astype(str) + "%")


if __name__ == "__main__":
    csv_path = download_data()
    dataframe = pd.read_csv(csv_path)
    validate_raw_data(dataframe)
