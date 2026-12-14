import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px
import streamlit as st
from src.copilot import generate_retention_plan
from src.predict import predict_customer

st.set_page_config(page_title="Customer Churn & Retention Copilot", layout="wide")
st.title("Customer Churn Prediction & Retention Copilot")
st.caption("Predict churn risk, inspect SHAP risk drivers, and generate tailored retention offers.")

with st.sidebar:
    st.header("Customer Profile")
    tenure = st.slider("Tenure (months)", 0, 72, 2)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 85.5, step=0.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=float(round(tenure * monthly_charges, 2)))
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": tenure,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": "No",
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}

if st.button("Predict Churn & Generate Retention Plan", type="primary"):
    prediction = predict_customer(customer)
    prob_pct = prediction["churn_probability"] * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Churn Probability", f"{prob_pct:.1f}%")
    col2.metric("Risk Tier", prediction["risk_tier"])
    col3.metric("Monthly Spend", f"${monthly_charges:.2f}")

    st.subheader("Top SHAP Risk Drivers")
    drivers_df = prediction["top_drivers"]
    fig = px.bar(
        drivers_df,
        x="impact",
        y="feature",
        orientation="h",
        color="impact",
        color_continuous_scale=["#2ecc71", "#e74c3c"],
        labels={"impact": "SHAP Impact (Churn Log-Odds)", "feature": "Feature"},
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False, height=300)
    st.plotly_chart(fig, width="stretch")

    st.subheader("AI Retention Copilot")
    with st.spinner("Generating personalized retention plan..."):
        plan = generate_retention_plan(customer, prediction)
    st.markdown(plan)
