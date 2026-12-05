# Financial Fraud Detection using Machine Learning

## Project Overview
This project uses Machine Learning to detect fraudulent financial transactions. It uses the IEEE-CIS Fraud Detection dataset and LightGBM classification to identify suspicious transactions.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- Streamlit
- Joblib

## Machine Learning Algorithms
- Logistic Regression
- Random Forest
- Extra Trees
- XGBoost
- LightGBM

LightGBM is selected as the final model based on model comparison and evaluation.

## Features
- Upload transaction data through CSV files.
- Predict fraudulent and legitimate transactions.
- Display fraud probability.
- Show transaction prediction results.
- Download prediction results as CSV.

## Project Structure
```text
Financial-Fraud-Detection/
├── app.py
├── requirements.txt
├── models/
│   ├── lightgbm_fraud_model.pkl
│   └── fraud_preprocessor.pkl
├── demo_fraud.csv
├── demo_legitimate.csv
├── demo_mixed.csv
└── fraud_test_data.csv
```

## How to Run Locally

1. Clone this repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit application:

```bash
streamlit run app.py
```

## Dataset
IEEE-CIS Financial Fraud Detection Dataset.

## Project Status
Machine Learning model training and Streamlit application implemented. Deployment and further improvements are in progress.

## Author
Kundan Kumar