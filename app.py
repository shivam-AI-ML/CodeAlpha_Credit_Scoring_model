import streamlit as st
import pandas as pd
import joblib

# ==================================
# LOAD MODEL AND SCALER
# ==================================

model = joblib.load("model/credit_model.pkl")
scaler = joblib.load("model/scaler.pkl")

# ==================================
# PAGE SETTINGS
# ==================================

st.set_page_config(
    page_title="Credit Scoring App",
    page_icon="💳",
    layout="centered"
)

# ==================================
# TITLE
# ==================================

st.title("💳 Credit Scoring Prediction System")

st.write(
    "Enter customer details to predict "
    "default risk."
)

# ==================================
# USER INPUTS
# ==================================

income = st.number_input(
    "Income",
    min_value=0,
    value=50000
)

debt = st.number_input(
    "Debt",
    min_value=0,
    value=10000
)

late_payments = st.number_input(
    "Late Payments",
    min_value=0,
    value=2
)

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=30
)

used_credit = st.number_input(
    "Used Credit",
    min_value=0,
    value=3000
)

credit_limit = st.number_input(
    "Credit Limit",
    min_value=1,
    value=10000
)

# ==================================
# FEATURE ENGINEERING
# ==================================

dti_ratio = debt / income if income > 0 else 0

credit_utilization = (
    used_credit / credit_limit
)

# ==================================
# PREDICTION BUTTON
# ==================================

if st.button("Predict"):

    input_data = pd.DataFrame([[
        income,
        debt,
        late_payments,
        age,
        used_credit,
        credit_limit,
        dti_ratio,
        credit_utilization
    ]], columns=[
        "Income",
        "Debt",
        "LatePayments",
        "Age",
        "UsedCredit",
        "CreditLimit",
        "DTI_Ratio",
        "Credit_Utilization"
    ])

    # SCALE DATA
    input_scaled = scaler.transform(input_data)

    # PREDICTION
    prediction = model.predict(input_scaled)[0]

    # PROBABILITY
    probability = model.predict_proba(
        input_scaled
    )[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            f"⚠ High Default Risk "
            f"({probability*100:.2f}%)"
        )

    else:

        st.success(
            f"✅ Low Default Risk "
            f"({(1-probability)*100:.2f}%)"
        )

    st.write("---")

    st.write("### Feature Values")

    st.write(f"DTI Ratio: {dti_ratio:.2f}")

    st.write(
        f"Credit Utilization: "
        f"{credit_utilization:.2f}"
    )