import streamlit as st
import numpy as np
import pickle
import os
print(os.getcwd())



# Load models
ml_model = pickle.load(open("ml_model.pkl", "rb"))
dl_model = pickle.load(open("dl_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Smart Diabetes Detection")

st.title("🩺 Smart Diabetes Detection System")

st.write("Enter patient medical details:")

# Inputs
preg = st.number_input("Pregnancies", 0, 20)
glucose = st.number_input("Glucose Level", 0, 300)
bp = st.number_input("Blood Pressure", 0, 200)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin Level", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.number_input("Age", 1, 120)

if st.button("Predict"):
    data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    data = scaler.transform(data)

    ml_result = ml_model.predict(data)[0]
    dl_result = dl_model.predict(data)[0]

    st.subheader("Results")
    st.write("ML Prediction:", "Diabetic" if ml_result else "Non-Diabetic")
    st.write("DL Prediction:", "Diabetic" if dl_result else "Non-Diabetic")
