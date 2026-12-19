import streamlit as st
import numpy as np
import pickle

# Load trained model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Page configuration
st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓"
)

# Application title
st.title("🎓 Student Placement Prediction")

st.write(
    "Enter your CGPA and IQ to predict your placement status."
)

# User inputs
cgpa = st.number_input(
    "Enter your CGPA",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.1
)

iq = st.number_input(
    "Enter your IQ",
    min_value=0,
    max_value=200,
    value=100
)

# Prediction button
if st.button("Predict Placement"):

    # Prepare input data
    input_data = np.array([[cgpa, iq]])

    # Apply the same scaling used during training
    scaled_data = scaler.transform(input_data)

    # Make prediction
    prediction = model.predict(scaled_data)

    # Display result
    if prediction[0] == 1:
        st.success("Congratulations! Student is likely to be Placed 🎉")
    else:
        st.error("Student is not likely to be Placed.")

