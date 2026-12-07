import streamlit as st
import pandas as pd
import joblib

# 1. Load saved model, scaler, and feature columns
model = joblib.load("LR_Heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# Page configuration
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")
st.title("❤️ Heart Disease Prediction App")
st.markdown("Enter the patient's clinical parameters below to predict the likelihood of heart disease.")

# 2. User Input Form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=120, value=45)
        sex = st.selectbox("Sex", ["M", "F"])
        chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=250, value=120)
        cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=0, max_value=700, value=200)
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
        )

    with col2:
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.number_input("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
        oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=-3.0, max_value=10.0, value=1.0, step=0.1)
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    submit_button = st.form_submit_button("Predict")

# 3. Preprocess Inputs & Predict
if submit_button:
    # Build input DataFrame matching your exact encoded columns
    input_data = {
        "Age": [age],
        "RestingBP": [resting_bp],
        "Cholesterol": [cholesterol],
        "FastingBS": [fasting_bs],
        "MaxHR": [max_hr],
        "Oldpeak": [oldpeak],
        "Sex_M": [1 if sex == "M" else 0],
        "ChestPainType_ATA": [1 if chest_pain == "ATA" else 0],
        "ChestPainType_NAP": [1 if chest_pain == "NAP" else 0],
        "ChestPainType_TA": [1 if chest_pain == "TA" else 0],
        "RestingECG_Normal": [1 if resting_ecg == "Normal" else 0],
        "RestingECG_ST": [1 if resting_ecg == "ST" else 0],
        "ExerciseAngina_Y": [1 if exercise_angina == "Y" else 0],
        "ST_Slope_Flat": [1 if st_slope == "Flat" else 0],
        "ST_Slope_Up": [1 if st_slope == "Up" else 0],
    }

    input_df = pd.DataFrame(input_data)

    # Ensure exact column order from columns.pkl (excluding target if saved)
    feature_cols = [col for col in expected_columns if col != "HeartDisease"]
    input_df = input_df.reindex(columns=feature_cols, fill_value=0)

    # Scale ALL features using the saved scaler
    input_scaled = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    # 4. Display Results
    st.divider()
    if prediction == 1:
        st.error(f"⚠️ **High Risk of Heart Disease** (Risk Probability: {probability:.1%})")
    else:
        st.success(f"✅ **Low Risk of Heart Disease** (Risk Probability: {probability:.1%})")