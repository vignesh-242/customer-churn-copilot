# Customer Churn Prediction & Retention Copilot

**Live Demo:** [Open Streamlit App](https://customer-churn-copilot-jtmfq78kzyrhcpmxirpjpo.streamlit.app/)

End-to-end machine learning and GenAI application that predicts telecom customer churn, explains risk drivers with SHAP, and drafts personalized retention offers using the Gemini API.

## Results & Key Findings
- **Best Model**: Logistic Regression (`ROC-AUC: 0.8465`, `Recall (Churn): 78%`), benchmarked against Random Forest (`0.8407`) and XGBoost (`0.8426`).
- **Top SHAP Churn Drivers**: `avg_monthly_spend`, `tenure`, `InternetService_Fiber optic`, `TotalCharges`, and `Contract_Month-to-month`.

## Tech Stack
- **Data & ML**: Python, Pandas, Scikit-learn, XGBoost, SHAP
- **GenAI**: Google Gemini API (`google-genai`)
- **App & Testing**: Streamlit, Plotly, Pytest

## Run Locally
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.ingest
python -m src.preprocess
python -m src.train
streamlit run app/streamlit_app.py

