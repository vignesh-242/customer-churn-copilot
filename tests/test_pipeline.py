import pandas as pd
from src.preprocess import clean_and_engineer
from src.predict import predict_customer


def test_clean_and_engineer_handles_blank_total_charges():
    sample = pd.DataFrame([{
        "customerID": "0001-TEST",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 55.0,
        "TotalCharges": " ",
        "Churn": "No",
    }])
    cleaned = clean_and_engineer(sample)
    assert cleaned["TotalCharges"].iloc[0] == 0.0
    assert cleaned["num_services"].iloc[0] == 2
    assert cleaned["is_auto_pay"].iloc[0] == 1
    assert "customerID" not in cleaned.columns


def test_predict_customer_output_schema():
    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 171.0,
    }
    result = predict_customer(sample_customer)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_tier"] in {"Low", "Medium", "High"}
    assert len(result["top_drivers"]) == 3
