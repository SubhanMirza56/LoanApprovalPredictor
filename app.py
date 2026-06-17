import streamlit as st
import numpy as np
import joblib

# Load model + scaler
model = joblib.load("LoanApprovalPredictionModel.pkl")
scaler = joblib.load("scalarfeatures.joblib")

# ---------------- UI CONFIG ----------------
st.set_page_config(page_title="Loan Approval AI", page_icon="🏦", layout="centered")

st.markdown(
    """
    <h1 style='text-align:center; color:#2E86C1;'>🏦 Loan Approval Predictor</h1>
    <p style='text-align:center;'>AI-powered system to check loan approval instantly</p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------- ENCODING MAPS ----------------
gender_map = {"Male": 1, "Female": 0}
married_map = {"Yes": 1, "No": 0}
education_map = {"Graduate": 1, "Not Graduate": 0}
self_employed_map = {"Yes": 1, "No": 0}

property_map = {
    "Rural": [1, 0, 0],
    "Semiurban": [0, 1, 0],
    "Urban": [0, 0, 1]
}

# ---------------- INPUT UI ----------------
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    credit_history = st.selectbox("Credit History", [1.0, 0.0])

with col2:
    applicant_income = st.number_input("Applicant Income", min_value=0)
    coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
    loan_amount = st.number_input("Loan Amount", min_value=0)
    loan_term = st.number_input("Loan Amount Term", min_value=0)

property_area = st.radio("Property Area", ["Rural", "Semiurban", "Urban"])

st.markdown("---")

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Loan Approval"):

    # ---- Encoding categorical features ----
    gender = gender_map[gender]
    married = married_map[married]
    education = education_map[education]
    self_employed = self_employed_map[self_employed]

    if dependents == "3+":
        dependents = 3
    else:
        dependents = int(dependents)

    property_encoded = property_map[property_area]

    # ---- Scaling numeric features ----
    numeric = np.array([[applicant_income, coapplicant_income, loan_amount, loan_term]])
    scaled = scaler.transform(numeric)

    # ---- Final feature vector (ORDER MUST MATCH TRAINING) ----
    final_input = np.array([[
        gender,
        married,
        dependents,
        education,
        self_employed,
        scaled[0][0],
        scaled[0][1],
        scaled[0][2],
        scaled[0][3],
        credit_history,
        *property_encoded
    ]])

    # ---- Prediction ----
    prediction = model.predict(final_input)[0]
    prob = model.predict_proba(final_input)[0][1] if hasattr(model, "predict_proba") else None

    # ---- UI OUTPUT ----
    if prediction == 1:
        st.success("🎉 Loan Approved!")
        st.balloons()
    else:
        st.error("❌ Loan Rejected")

    if prob is not None:
        st.progress(float(prob))
        st.write(f"Approval Probability: **{prob:.2f}**")