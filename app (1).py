
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")

st.write(
    "Upload customer data to predict "
    "which customers are likely to leave."
)

# Load trained model
model = joblib.load("customer_churn_model_compressed.pkl")

features = joblib.load("customer_churn_features.pkl")

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Customer Dataset")

    st.dataframe(data.head())

    # Prepare data
    customer_ids = (
        data["customerID"]
        if "customerID" in data.columns
        else pd.Series(range(len(data)))
    )

    data = data.drop(
        columns=["customerID", "Churn"],
        errors="ignore"
    )

    if "TotalCharges" in data.columns:

        data["TotalCharges"] = pd.to_numeric(
            data["TotalCharges"],
            errors="coerce"
        )

        data["TotalCharges"] = data[
            "TotalCharges"
        ].fillna(data["TotalCharges"].median())

    # Encode categorical variables
    data = pd.get_dummies(
        data,
        drop_first=True,
        dtype=int
    )

    # Match training features
    data = data.reindex(
        columns=features,
        fill_value=0
    )

    # Predict
    predictions = model.predict(data)

    probabilities = model.predict_proba(data)[:, 1]

    results = pd.DataFrame({
        "Customer ID": customer_ids,
        "Churn Prediction": [
            "Yes" if p == 1 else "No"
            for p in predictions
        ],
        "Churn Probability": probabilities
    })

    st.subheader("Prediction Results")

    st.dataframe(results)

    total_customers = len(results)

    churned = int((predictions == 1).sum())

    churn_rate = (
        churned / total_customers * 100
        if total_customers > 0 else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        total_customers
    )

    col2.metric(
        "Predicted Churn",
        churned
    )

    col3.metric(
        "Predicted Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.subheader("Churn Distribution")

    st.bar_chart(
        results["Churn Prediction"].value_counts()
    )

    csv = results.to_csv(index=False)

    st.download_button(
        "Download Predictions",
        csv,
        "churn_predictions.csv",
        "text/csv"
    )
