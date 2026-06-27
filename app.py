import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_icon="🏥", page_title='Heart Disease Prediction', layout='wide')

# load ls model
ls = joblib.load('ls_model.joblib')

df = pd.read_csv('Cleaned_data.csv')

with st.sidebar:
    st.title('Heart Disease Prediction App')
    st.image('heart.jpeg')
    
with st.container(border=True):

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120)
        gender = st.radio("Gender", ["Male", "Female"])
        chest_pain = st.selectbox("Chest Pain Type", options=["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
        resting_bp = st.number_input("Resting BP", min_value=50, max_value=200)
        cholesterol = st.number_input("Cholesterol", min_value=100, max_value=500)
        fasting_bs = st.radio("Fasting Blood Sugar", options=["Yes", "No"])

    with col2:
        resting_ecg = st.selectbox("Resting ECG", options=["Normal", "ST-T abnormality", "Left Ventricular Hypertrophy"])
        max_hr = st.number_input("Max Heart Rate", min_value=1, max_value=250)
        exercise_angina = st.radio("Exercise Induced Angina", options=["Yes", "No"])
        oldpeak = st.number_input("Old Peak", min_value=0.0, max_value=10.0)
        slope = st.selectbox("Slope",options=["Upsloping", "Flat", "Downsloping"])
        vessels = st.selectbox("No of Major Vessels", sorted(df["num_major_vessels"].unique()))
        thal = st.selectbox("Thal", options=["Normal", "Fixed Defect", "Reversible Defect", "Unknown"])
        
gender = 1 if gender=="Male" else 0

fasting_bs = 1 if fasting_bs=="Yes" else 0

exercise_angina = 1 if exercise_angina=="Yes" else 0

cp_map = {"Typical Angina":0,"Atypical Angina":1,"Non-anginal Pain":2,"Asymptomatic":3}
rest_map = {"Normal":0, "ST-T abnormality":1, "Left Ventricular Hypertrophy":2}
slope_map = {"Upsloping":0,"Flat":1,"Downsloping":2}
thal_map = {"Normal":0,"Fixed Defect":1,"Reversible Defect":2,"Unknown":3}

cp = cp_map[chest_pain]
restecg = rest_map[resting_ecg]
slope = slope_map[slope]
thal = thal_map[thal]


if st.button("❤️ Predict", use_container_width=True):

    input_data = pd.DataFrame({
    'age':[age],
    'sex':[gender],
    'chest_pain_type':[cp],
    'resting_bp':[resting_bp],
    'cholestrol':[cholesterol],
    'fasting_blood_sugar':[fasting_bs],
    'restecg':[restecg],
    'max_heart_rate':[max_hr],
    'excercise_induced_angina':[exercise_angina],
    'oldpeak':[oldpeak],
    'slope':[slope],
    'num_major_vessels':[vessels],
    'thal':[thal]
})
    input_data = input_data[ls.feature_names_in_]


    prediction = ls.predict(input_data)[0]

    probability = ls.predict_proba(input_data)

    if prediction == 1:

        st.error("⚠️ High Risk of Heart Disease")

    else:

        st.success("✅ Low Risk of Heart Disease")

    st.progress(float(probability[0][1]))
    st.write("Risk Probability:", round(probability[0][1]*100,2),"%")
    st.dataframe(input_data)