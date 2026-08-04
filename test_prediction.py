import joblib
import numpy as np

# Load model and scaler
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Input features:
# Academic_Engagement
# Parent_Education
# Previous_Performance
# Lifestyle_Score
# Social_Score

student_data = np.array([[8, 12, 85, 7, 8]])

# Scale input
student_data = scaler.transform(student_data)

# Predict
prediction = model.predict(student_data)

print("Predicted G3 Score:", prediction[0])