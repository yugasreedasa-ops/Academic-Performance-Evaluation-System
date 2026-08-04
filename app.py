import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load files
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
features = joblib.load("models/features.pkl")

st.title("Academic Performance Evaluation System")

st.write("Enter student details to predict Final Grade (G3)")

# Create empty input dataframe with all 41 features
input_data = pd.DataFrame(columns=features)

# Default values
for feature in features:
    input_data.loc[0, feature] = 0


# Important numerical inputs
if "age" in features:
    input_data["age"] = st.number_input(
        "Age",
        min_value=15,
        max_value=25,
        value=18
    )

if "studytime" in features:
    input_data["studytime"] = st.number_input(
        "Study Time (1-4)",
        min_value=1,
        max_value=4,
        value=2
    )

if "failures" in features:
    input_data["failures"] = st.number_input(
        "Past Failures",
        min_value=0,
        max_value=4,
        value=0
    )

if "absences" in features:
    input_data["absences"] = st.number_input(
        "Absences",
        min_value=0,
        max_value=100,
        value=5
    )

if "G1" in features:
    input_data["G1"] = st.number_input(
        "First Period Grade (G1)",
        min_value=0,
        max_value=20,
        value=10
    )

if "G2" in features:
    input_data["G2"] = st.number_input(
        "Second Period Grade (G2)",
        min_value=0,
        max_value=20,
        value=10
    )


if st.button("Predict Final Grade"):

    # Convert all values to numeric
    input_data = input_data.astype(float)

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    grade = np.clip(prediction[0], 0, 20)

    st.success(
        f"Predicted Final Grade (G3): {grade:.2f}/20"
    )

    if grade >= 16:
        status = "Excellent Performance"
    elif grade >= 12:
        status = "Good Performance"
    elif grade >= 10:
        status = "Average Performance"
    else:
        status = "Needs Improvement"

    st.info(f"Performance Level: {status}")