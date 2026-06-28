import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt


model = joblib.load('churn_model.pkl')
explainer = joblib.load('shap_explainer.pkl')

st.set_page_config(page_title="Churn Predictor", layout="wide")
st.title("Customer Churn Predictor")
st.markdown("Predict whether a customer will churn and understand **why**.")

st.sidebar.header("Customer Details")
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
total_charges = monthly_charges * tenure

senior = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.sidebar.selectbox("Has Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Has Dependents", ["No", "Yes"])
phone_service = st.sidebar.selectbox("Phone Service", ["No", "Yes"])
paperless = st.sidebar.selectbox("Paperless Billing", ["No", "Yes"])

contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])

input_dict = {
    'gender': [1 if gender == "Male" else 0],
    'SeniorCitizen': [1 if senior == "Yes" else 0],
    'Partner': [1 if partner == "Yes" else 0],
    'Dependents': [1 if dependents == "Yes" else 0],
    'tenure': [tenure],
    'PhoneService': [1 if phone_service == "Yes" else 0],
    'PaperlessBilling': [1 if paperless == "Yes" else 0],
    'MonthlyCharges': [monthly_charges],
    'TotalCharges': [total_charges],
    'MultipleLines_No phone service': [0],
    'MultipleLines_Yes': [0],
    'InternetService_Fiber optic': [1 if internet == "Fiber optic" else 0],
    'InternetService_No': [1 if internet == "No" else 0],
    'OnlineSecurity_No internet service': [0],
    'OnlineSecurity_Yes': [0],
    'OnlineBackup_No internet service': [0],
    'OnlineBackup_Yes': [0],
    'DeviceProtection_No internet service': [0],
    'DeviceProtection_Yes': [0],
    'TechSupport_No internet service': [0],
    'TechSupport_Yes': [0],
    'StreamingTV_No internet service': [0],
    'StreamingTV_Yes': [0],
    'StreamingMovies_No internet service': [0],
    'StreamingMovies_Yes': [0],
    'Contract_One year': [1 if contract == "One year" else 0],
    'Contract_Two year': [1 if contract == "Two year" else 0],
    'PaymentMethod_Credit card (automatic)': [1 if payment == "Credit card (automatic)" else 0],
    'PaymentMethod_Electronic check': [1 if payment == "Electronic check" else 0],
    'PaymentMethod_Mailed check': [1 if payment == "Mailed check" else 0],
}

input_df = pd.DataFrame(input_dict)

prob = model.predict_proba(input_df)[0][1]
prediction = "Will Churn" if prob >= 0.5 else "Will Stay"

col1, col2 = st.columns(2)
with col1:
    st.metric("Prediction", prediction)
with col2:
    st.metric("Churn Probability", f"{prob:.1%}")

st.progress(float(prob))

st.subheader("Why this prediction?")
shap_values = explainer.shap_values(input_df)

fig, ax = plt.subplots(figsize=(10, 4))
shap.summary_plot(shap_values[:, :, 1], input_df, plot_type='bar', show=False)
plt.tight_layout()
st.pyplot(fig)
plt.close()