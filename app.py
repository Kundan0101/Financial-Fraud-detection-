
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# Load trained model and preprocessor
@st.cache_resource
def load_models():
    model = joblib.load("models/lightgbm_fraud_model.pkl")
    preprocessor = joblib.load("models/fraud_preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_models()

# Application title
st.title("Financial Fraud Detection System")
st.write("Machine Learning based fraud detection using LightGBM.")

st.divider()

# Upload transaction file
st.subheader("Upload Transaction Data")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.write("Uploaded Data Preview")
    st.dataframe(data.head())

    # Remove unnecessary columns
    input_data = data.drop(
        columns=["TransactionID", "isFraud"],
        errors="ignore"
    )

    expected_features = list(preprocessor.feature_names_in_)

    missing_features = [
        col for col in expected_features
        if col not in input_data.columns
    ]

    extra_features = [
        col for col in input_data.columns
        if col not in expected_features
    ]

    if missing_features:
        st.error(f"Missing features: {missing_features[:10]}")

    elif extra_features:
        st.error(f"Unexpected features: {extra_features[:10]}")

    else:

        input_data = input_data[expected_features]

        if st.button("Predict Fraud"):

            processed_data = preprocessor.transform(input_data)

            predictions = model.predict(processed_data)
            probabilities = model.predict_proba(processed_data)[:, 1]

            results = pd.DataFrame({
                "Prediction": [
                    "Fraud" if p == 1 else "Legitimate"
                    for p in predictions
                ],
                "Fraud Probability (%)": (
                    probabilities * 100
                ).round(2)
            })

            st.subheader("Prediction Results")
            st.dataframe(results)

            fraud_count = (predictions == 1).sum()
            legitimate_count = (predictions == 0).sum()

            col1, col2 = st.columns(2)

            col1.metric("Fraud Transactions", int(fraud_count))
            col2.metric("Legitimate Transactions", int(legitimate_count))

            st.download_button(
                "Download Results",
                results.to_csv(index=False),
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )
