import streamlit as st
import pandas as pd
import numpy as np
import joblib  # ← changed from pickle
import os
import base64

st.title("🫀 Heart Disease Predictor")

tab1, tab2, tab3 = st.tabs(['Predict','Bulk Predict','Model Information'])

BASE_DIR = os.path.dirname(__file__)

algonames = ["Decision Tree", "Logistic Regression", "Gradient Boosting"]
modelnames = ["tree.pkl", "LogisticRegression.pkl", "gradient_boosting_model.pkl"]

# Function for single-row prediction
def predict_heart_disease(data):
    predictions = []
    for modelname in modelnames:
        model_path = os.path.join(BASE_DIR, modelname)
        model = joblib.load(model_path)  # ← changed
        prediction = model.predict(data)
        predictions.append(prediction[0])
    return predictions

# Function for bulk prediction
def predict_heart_disease_bulk(data):
    predictions = []
    for modelname in modelnames:
        model_path = os.path.join(BASE_DIR, modelname)
        model = joblib.load(model_path)  # ← changed
        prediction = model.predict(data)
        predictions.append(prediction)
    return predictions

# Function to create a CSV download link
def generate_download_link(df, filename="predictions.csv"):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">📥 Download CSV File</a>'
    return href

with tab1:

    age = st.number_input("Age (years)", min_value=0, max_value=150)
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type",
                              ["Typical Angina", "Atypical Angina",
                               "Non-Anginal Pain", "Asymptomatic"])

    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input("Serum Cholesterol (mm/dl)", min_value=0)
    fasting_bs = st.selectbox("Fasting Blood Sugar", ["<= 120 mg/dl", "> 120 mg/dl"])

    resting_ecg = st.selectbox("Resting ECG Results",
                               ["Normal", "ST-T Wave Abnormality",
                                "Left Ventricular Hypertrophy"])

    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)

    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])

    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)

    st_slope = st.selectbox("Slope of Peak Exercise ST Segment",
                            ["Upsloping", "Flat", "Downsloping"])

    # Convert categorical to numeric
    sex = 0 if sex == "Male" else 1
    chest_pain = ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"].index(chest_pain)
    fasting_bs = 1 if fasting_bs == "> 120 mg/dl" else 0
    resting_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
    exercise_angina = 1 if exercise_angina == "Yes" else 0
    st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

    input_data = pd.DataFrame([{
        'Age': age,
        'Sex': sex,
        'ChestPainType': chest_pain,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'RestingECG': resting_ecg,
        'MaxHR': max_hr,
        'ExerciseAngina': exercise_angina,
        'Oldpeak': oldpeak,
        'ST_Slope': st_slope
    }])

    if st.button("Submit"):

        st.subheader("Results")
        st.write("----------------------------------")

        result = predict_heart_disease(input_data)

        for i in range(len(result)):
            st.subheader(algonames[i])

            if result[i] == 0:
                st.success("No Heart Disease Detected")
            else:
                st.error("Heart Disease Detected")

        st.write("----------------------------------")

with tab2:
    st.title("Upload CSV File")
    st.subheader('Instructions to note before uploading the file:')
    st.info("""
    1. No NaN values allowed.
    2. Total 11 features in this order ('Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope').
    3. Check the spellings of the feature names.
    4. Feature values conventions:
        - Age: age of the patient [years]
        - Sex: sex of the patient [0: Male, 1: Female]
        - ChestPainType: [3: Typical Angina, 0: Atypical Angina, 1: Non-Anginal Pain, 2: Asymptomatic]
        - RestingBP: resting blood pressure [mm Hg]
        - Cholesterol: serum cholesterol [mm/dl]
        - FastingBS: fasting blood sugar [1: if FastingBS > 120 mg/dl, 0: otherwise]
        - RestingECG: resting electrocardiogram results [0: Normal, 1: ST-T wave abnormality, 2: Left Ventricular Hypertrophy]
        - MaxHR: maximum heart rate achieved [Numeric value between 60 and 202]
        - ExerciseAngina: exercise-induced angina [1: Yes, 0: No]
        - Oldpeak: oldpeak = ST [Numeric value measured in depression]
        - ST_Slope: the slope of the peak exercise ST segment [0: upsloping, 1: flat, 2: downsloping]
    """)

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("Data Preview:")
        st.dataframe(data.head())

        if st.button("Bulk Predict"):
            results = predict_heart_disease_bulk(data)
            data['Prediction'] = results[2]
            data['Result'] = data['Prediction'].apply(lambda x: "Heart Disease Detected" if x == 1 else "No Heart Disease")
            st.subheader("Bulk Prediction Results (Gradient Boosting)")
            st.dataframe(data)
            st.markdown(generate_download_link(data, filename="predicted_heart_disease.csv"), unsafe_allow_html=True)

with tab3:
    import plotly.express as px
    data = {'Decision Trees': 80.97, 'Logistic Regression': 85.86, 'Gradient Boost': 86.80, 'Support Vector Machine': 84.22}
    Models = list(data.keys())
    Accuracies = list(data.values())
    df = pd.DataFrame(list(zip(Models, Accuracies)), columns=['Models', 'Accuracies'])
    fig = px.bar(df, y='Accuracies', x='Models', color='Models', title="Model Accuracy Comparison")
    st.plotly_chart(fig)