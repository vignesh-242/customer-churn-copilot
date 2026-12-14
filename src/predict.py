from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

from src.preprocess import SERVICE_COLS

MODEL_PATH = Path("models/churn_pipeline.joblib")


def engineer_single_row(customer: dict) -> pd.DataFrame:
    df = pd.DataFrame([customer])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["avg_monthly_spend"] = (df["TotalCharges"] / (df["tenure"] + 1)).round(2)
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["is_auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    return df


def predict_customer(customer: dict, model_path: Path = MODEL_PATH) -> dict:
    pipeline = joblib.load(model_path)
    X_row = engineer_single_row(customer)

    prob = float(pipeline.predict_proba(X_row)[0, 1])
    risk_tier = "High" if prob >= 0.65 else "Medium" if prob >= 0.35 else "Low"

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    X_t = preprocessor.transform(X_row)
    feature_names = preprocessor.get_feature_names_out()

    background = np.zeros((1, X_t.shape[1]))
    explainer = shap.Explainer(model, background)
    shap_vals = explainer(X_t).values[0]
    if shap_vals.ndim > 1:
        shap_vals = shap_vals[:, 1]

    top_idx = np.argsort(np.abs(shap_vals))[::-1][:3]
    top_drivers = [
        {"feature": str(feature_names[i]), "impact": round(float(shap_vals[i]), 4)}
        for i in top_idx
    ]

    return {
        "churn_probability": round(prob, 4),
        "risk_tier": risk_tier,
        "top_drivers": top_drivers,
    }
