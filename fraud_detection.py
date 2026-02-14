# Activate venv:
# .\venv\Scripts\Activate.ps1
# Run app:
# streamlit run fraud_detection.py

import streamlit as st
import pandas as pd
import joblib

# Load trained pipeline model
model = joblib.load("fraud_detection_pipeline.pkl")

# ------------------ UI ------------------

st.set_page_config(page_title="Fraud Detection App", page_icon="💳")

st.title("💳 Fraud Detection Prediction App")
st.markdown("Enter transaction details below and click **Predict**.")

st.divider()

# ------------------ Inputs ------------------

transaction_type = st.selectbox(
    "Transaction Type",
    ["PAYMENT", "TRANSFER", "CASH_OUT", "DEPOSIT"]
)

amount = st.number_input(
    "Amount",
    min_value=0.0,
    value=1000.0
)

oldbalanceOrg = st.number_input(
    "Old Balance (Sender)",
    min_value=0.0,
    value=1000.0
)

newbalanceOrig = st.number_input(
    "New Balance (Sender)",
    min_value=0.0,
    value=900.0
)

oldbalanceDest = st.number_input(
    "Old Balance (Receiver)",
    min_value=0.0,
    value=0.0
)

newbalanceDest = st.number_input(
    "New Balance (Receiver)",
    min_value=0.0,
    value=0.0
)

st.divider()

# ------------------ Prediction ------------------

if st.button("Predict"):

    # Create dataframe (must match training columns exactly)
    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest
    }])

    try:
        prediction = model.predict(input_data)
        result = prediction[0]

        # Probability (if model supports it)
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_data)[0][1]
        else:
            probability = None

        st.subheader("Prediction Result")

        if result == 1:
            st.error("🚨 This transaction may be FRAUD!")
        else:
            st.success("✅ This transaction looks LEGITIMATE.")

        if probability is not None:
            st.write(f"Fraud Probability: **{probability:.2%}**")

    except Exception as e:
        st.error("Something went wrong during prediction.")
        st.write(e)
