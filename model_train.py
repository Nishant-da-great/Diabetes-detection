import streamlit as st
import numpy as np
import joblib

def predict_diabetes(input_data):
    # Load model and scaler
    loaded_model = joblib.load('model_dumped.joblib')
    loaded_scaler = joblib.load('scaler_dumped.joblib')

    print("Input data shape:", input_data.shape)
    print("Scaler expects features:", loaded_scaler.n_features_in_)


    input_scaled = loaded_scaler.transform(input_data)

    prediction = loaded_model.predict(input_scaled)

    return prediction[0]


st.title(' Diabetes Prediction')
st.header('Predict Diabetes using Logistic Regression')
st.subheader('Enter your details below:')


age = st.number_input('Enter your age:', min_value=1, max_value=120, step=1)
bmi = st.number_input('Enter your BMI:')
glucose = st.number_input('Enter your glucose level:')
ldl = st.number_input('Enter your LDL level:')
hdl = st.number_input('Enter your HDL level:')
triglycerides = st.number_input('Enter your triglycerides level:')
familyhistory = st.selectbox('Family history of diabetes:', ('Yes', 'No'))
hypertension = st.selectbox('Hypertension:', ('Yes', 'No'))


familyhistory_num = 1 if familyhistory == 'Yes' else 0
hypertension_num = 1 if hypertension == 'Yes' else 0


input_data = np.array([[age, bmi, glucose, ldl, hdl, triglycerides, familyhistory_num, hypertension_num]])


if st.button('Predict'):
    result = predict_diabetes(input_data)
    if result == 1:
        st.error("The patient is **likely to have Diabetes.**")
    else:
        st.success(" The patient is **unlikely to have Diabetes.**")
