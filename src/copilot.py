import os
from dotenv import load_dotenv
from google import genai

from src.predict import predict_customer

load_dotenv()


def generate_retention_plan(customer: dict, prediction: dict) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    drivers_text = ", ".join(
        f"{d['feature']} ({d['impact']:+.3f})" for d in prediction["top_drivers"]
    )

    if not api_key or api_key == "your_gemini_api_key_here":
        return (
            f"[Fallback Mode - add GEMINI_API_KEY to .env for live AI text]\n"
            f"Risk Tier: {prediction['risk_tier']} ({prediction['churn_probability']*100:.1f}%)\n"
            f"Top Drivers: {drivers_text}\n"
            f"Recommended Offer: Offer a 15% loyalty discount for switching from "
            f"{customer['Contract']} to a 1-year plan with complimentary Tech Support."
        )

    prompt = f"""You are a Customer Retention Strategist for a telecom company.
A customer has a {prediction['churn_probability']*100:.1f}% churn probability ({prediction['risk_tier']} risk).

Customer Profile:
- Tenure: {customer['tenure']} months
- Contract: {customer['Contract']}
- Internet Service: {customer['InternetService']}
- Monthly Charges: ${customer['MonthlyCharges']}
- Payment Method: {customer['PaymentMethod']}
- Top SHAP Risk Drivers: {drivers_text}

Write a concise response with:
1. Why they are at risk (2 sentences max)
2. Recommended retention offer (1 concrete offer)
3. Ready-to-send customer email (under 90 words, warm and specific)"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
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
    pred = predict_customer(sample_customer)
    print("Prediction:", pred)
    print("\n--- Retention Copilot ---\n")
    print(generate_retention_plan(sample_customer, pred))
