import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("data/raw/studentperformance.csv", sep=";")

print(df.head())
print(df.shape)
print(df.columns)

# Features and target
X = df.drop("G3", axis=1)
y = df["G3"]

# Convert categorical columns to numbers
X = pd.get_dummies(X, drop_first=True)

print("Final Features:")
print(X.columns)
print("Feature count:", X.shape[1])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_scaled, y)

# Save model and scaler
joblib.dump(model, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

# Save feature names for Streamlit later
joblib.dump(X.columns.tolist(), "models/features.pkl")

print("Model trained successfully")