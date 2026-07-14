import streamlit as st
import joblib
import numpy as np
import pandas as pd


scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")
model = joblib.load("churn_rf_model.pkl")

st.title("Welcome to the Churn Prediction App")
st.divider()
st.write("Please select **customer** values and hit the **prediction** button to get the Prediction")
st.divider()


age = st.number_input("Enter age", min_value=10, max_value=100, value=30)
gender = st.selectbox("Enter Gender", ["Male", "Female"])
tenure = st.number_input("Enter tenure", min_value=0, max_value=130, value=10)
monthly_charges = st.number_input("Enter Monthly Charges", min_value=30, max_value=150)
tech_support = st.selectbox("Enter Technical Support details", ["Yes", "No"])
total_charges = st.slider("Select total Charges", min_value=0, max_value=13000, value=1000, step=100)


contract_type = st.selectbox("Contract Type", ['Month-to-Month', 'One-Year', 'Two-Year'])
internet_service = st.selectbox("Internet Service", ['DSL', 'Fiber Optic', 'No'])
if internet_service == "No":
    internet_service = ""
    
st.divider()

predict_button = st.button("Predict")

if predict_button:

    gender_selected = 1 if gender == "Male" else 0
    support_selected = 1 if tech_support == "Yes" else 0

    raw_cat_df = pd.DataFrame({
        'ContractType': [contract_type],
        'InternetService': [internet_service]
    })

    encoded_array = encoder.transform(raw_cat_df)
    encoded_cols = list(encoder.get_feature_names_out(raw_cat_df.columns))
    df_encoded = pd.DataFrame(encoded_array, columns=encoded_cols)

    df_numerical = pd.DataFrame({
        'Age': [age],
        'Gender': [gender_selected],
        'Tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'TechSupport': [support_selected]
    })

    X = pd.concat([df_numerical, df_encoded], axis=1)

    expected_cols = [
        'Age', 'Gender', 'Tenure', 'MonthlyCharges', 'TotalCharges', 'TechSupport',
        'ContractType_Month-to-Month', 'ContractType_One-Year', 'ContractType_Two-Year',
        'InternetService_', 'InternetService_DSL', 'InternetService_Fiber Optic'
    ]

    X = X[expected_cols]
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to churn.")
    else:
        st.success("✅ Customer is likely to stay.")

else:
    st.info("Enter the customer details and click **Predict**.")
