import streamlit as st
import pickle
import numpy as np

# Load the trained model
try:
    model = pickle.load(open("models/best_model.pkl", "rb"))
except:
    st.error("Model is not loaded correctly! Please check the model file.")
    st.stop()

st.title("Heart Disease Prediction")

# Define input fields with correct types
age = st.number_input("Age", min_value=1, max_value=120, step=1)
sex = st.selectbox("Sex", [("Male", 1), ("Female", 0)])
cp = st.selectbox("Chest Pain Type", [("Typical Angina", 0), ("Atypical Angina", 1),
                                      ("Non-anginal Pain", 2), ("Asymptomatic", 3)])
trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, step=1)
chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, step=1)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [("No", 0), ("Yes", 1)])
restecg = st.selectbox("Resting ECG Results", [("Normal", 0), ("ST-T Wave Abnormality", 1),
                                               ("Left Ventricular Hypertrophy", 2)])
thalach = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, step=1)
exang = st.selectbox("Exercise Induced Angina", [("No", 0), ("Yes", 1)])
oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=6.2, step=0.1)
slope = st.selectbox("Slope of ST Segment", [("Upsloping", 0), ("Flat", 1), ("Downsloping", 2)])
ca = st.number_input("Major Vessels (0-3)", min_value=0, max_value=3, step=1)
thal = st.selectbox("Thalassemia", [("Normal", 1), ("Fixed Defect", 2), ("Reversible Defect", 3)])

# Convert categorical values to numerical
features = [
    age, sex[1], cp[1], trestbps, chol, fbs[1], restecg[1], thalach,
    exang[1], oldpeak, slope[1], ca, thal[1]
]

# Predict button
if st.button("Predict"):
    features_array = np.array(features).reshape(1, -1)
    prediction_proba = model.predict_proba(features_array)[0][1]  # Get probability of having heart disease

    # Convert probability to percentage
    probability_percentage = round(prediction_proba * 100, 2)

    # Risk categorization
    if probability_percentage < 40:
        risk_level = "Low Risk"
    elif 40 <= probability_percentage <= 70:
        risk_level = "Moderate Risk"
    else:
        risk_level = "High Risk"

    # Display results
    st.write(f"### Prediction: **{risk_level}**")
    st.write(f"#### Probability of Heart Disease: **{probability_percentage}%**")


