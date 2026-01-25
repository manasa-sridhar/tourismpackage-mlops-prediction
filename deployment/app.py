import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

# Load model from Hugging Face
model_path = hf_hub_download(
    repo_id="Manasa53/visit-with-us-rf-wellness",
    filename="rf_wellness_model.pkl"
)
model = joblib.load(model_path)

st.title("Wellness Tourism Package Prediction")

st.write("Enter customer details to predict purchase likelihood")

# --- User Inputs ---
age = st.number_input("Age", min_value=18, max_value=70, value=35)
city_tier = st.selectbox("City Tier", [1, 2, 3])
duration_pitch = st.number_input("Duration of Pitch (minutes)", value=15)
num_followups = st.number_input("Number of Follow-ups", value=3)
passport = st.selectbox("Passport Holder", [0, 1])
pitch_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)
monthly_income = st.number_input("Monthly Income", value=23000)

# --- Create input DataFrame ---
input_data = pd.DataFrame([{
    "Age": age,
    "CityTier": city_tier,
    "DurationOfPitch": duration_pitch,
    "NumberOfFollowups": num_followups,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_score,
    "MonthlyIncome": monthly_income
}])

# --- Prediction ---
if st.button("Predict"):
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("✅ Customer is likely to purchase the Wellness Package")
    else:
        st.warning("❌ Customer is unlikely to purchase the Wellness Package")
