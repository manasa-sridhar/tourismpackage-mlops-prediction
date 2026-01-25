import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

# -------------------------------
# Load model & feature schema
# -------------------------------
model_path = hf_hub_download(
    repo_id="Manasa53/visit-with-us-rf-wellness",
    filename="rf_wellness_model.pkl"
)

features_path = hf_hub_download(
    repo_id="Manasa53/visit-with-us-rf-wellness",
    filename="feature_names.pkl"
)


model = joblib.load(model_path)
feature_names = joblib.load(features_path)

# -------------------------------
# UI
# -------------------------------
st.title("Wellness Tourism Package Prediction")

st.write("Enter customer details to predict purchase likelihood")

# Inputs
Age = st.number_input("Age", 18, 80, 35)
TypeofContact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
CityTier = st.selectbox("City Tier", [1, 2, 3])
DurationOfPitch = st.number_input("Duration Of Pitch", 1, 120, 15)
Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
Gender = st.selectbox("Gender", ["Male", "Female"])
NumberOfPersonVisiting = st.number_input("Persons Visiting", 1, 10, 2)
NumberOfFollowups = st.number_input("Number of Followups", 1, 10, 3)
ProductPitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
PreferredPropertyStar = st.selectbox("Preferred Property Star", [3, 4, 5])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
NumberOfTrips = st.number_input("Number of Trips", 0, 50, 2)
Passport = st.selectbox("Passport", [0, 1])
PitchSatisfactionScore = st.selectbox("Pitch Satisfaction Score", [1, 2, 3, 4, 5])
OwnCar = st.selectbox("Own Car", [0, 1])
NumberOfChildrenVisiting = st.number_input("Children Visiting", 0, 5, 0)
MonthlyIncome = st.number_input("Monthly Income", 1000, 100000, 20000)

if st.button("Predict"):

    input_dict = {
        "Age": Age,
        "TypeofContact": TypeofContact,
        "CityTier": CityTier,
        "DurationOfPitch": DurationOfPitch,
        "Occupation": Occupation,
        "Gender": Gender,
        "NumberOfPersonVisiting": NumberOfPersonVisiting,
        "NumberOfFollowups": NumberOfFollowups,
        "ProductPitched": ProductPitched,
        "PreferredPropertyStar": PreferredPropertyStar,
        "MaritalStatus": MaritalStatus,
        "NumberOfTrips": NumberOfTrips,
        "Passport": Passport,
        "PitchSatisfactionScore": PitchSatisfactionScore,
        "OwnCar": OwnCar,
        "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
        "MonthlyIncome": MonthlyIncome
    }

    # 1️⃣ Create dataframe
    input_df = pd.DataFrame([input_dict])

    # 2️⃣ Drop index column if present
    input_df = input_df.drop(columns="__index_level_0__", errors="ignore")

    # 3️⃣ Encode
    input_encoded = pd.get_dummies(input_df)

    # 4️⃣ Align columns
    for col in feature_names:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    input_encoded = input_encoded[feature_names]

    # 5️⃣ Predict
    prediction = model.predict(input_encoded)[0]
    probability = model.predict_proba(input_encoded)[0][1]

    if prediction == 1:
        st.success(f"Likely to purchase (Probability: {probability:.2f})")
    else:
        st.warning(f"Unlikely to purchase (Probability: {probability:.2f})")
