from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocess import build_preprocessor

PROCESSED_PATH = Path("data/processed/telco_churn_clean.csv")
MODEL_PATH = Path("models/churn_pipeline.joblib")


def train_and_evaluate() -> None:
    df = pd.read_csv(PROCESSED_PATH)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    best_name = ""
    best_auc = -1.0
    best_pipeline = None

    print("\n--- Model Comparison (Test Set) ---")
    for name, model in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_test)[:, 1]
        preds = pipeline.predict(X_test)

        auc = roc_auc_score(y_test, probs)
        f1 = f1_score(y_test, preds)
        print(f"{name:20s} | ROC-AUC: {auc:.4f} | F1-Score: {f1:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipeline = pipeline

    print(f"\nBest Model: {best_name} (ROC-AUC: {best_auc:.4f})")
    best_preds = best_pipeline.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, best_preds, target_names=["Stayed", "Churned"]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved best pipeline to {MODEL_PATH}")

    preprocessor = best_pipeline.named_steps["preprocessor"]
    trained_model = best_pipeline.named_steps["model"]
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test.iloc[:200])
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.Explainer(trained_model, X_train_t)
    shap_values = explainer(X_test_t)
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    if mean_abs_shap.ndim > 1:
        mean_abs_shap = mean_abs_shap[:, 1]

    top_idx = np.argsort(mean_abs_shap)[::-1][:5]
    print("\nTop 5 Global SHAP Drivers:")
    for rank, idx in enumerate(top_idx, start=1):
        print(f"{rank}. {feature_names[idx]} (mean |SHAP| = {mean_abs_shap[idx]:.4f})")


if __name__ == "__main__":
    train_and_evaluate()
