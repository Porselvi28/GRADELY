import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
import joblib

# 1. Generate Sample Dataset
print("Generating synthetic dataset...")
np.random.seed(42)
n_samples = 1000

# Generate random CGPA and Previous GPA values
cgpa_data = np.random.normal(loc=7.0, scale=1.5, size=n_samples)
cgpa_data = np.clip(cgpa_data, 0.0, 10.0)

previous_gpa_data = np.random.normal(loc=cgpa_data, scale=0.5, size=n_samples)
previous_gpa_data = np.clip(previous_gpa_data, 0.0, 10.0)

# Generate Logic for Pass Probability
logit = -5 + (0.6 * cgpa_data) + (0.4 * previous_gpa_data) + np.random.normal(0, 0.5, n_samples)
probabilities = 1 / (1 + np.exp(-logit))
labels = (probabilities > 0.5).astype(int)

# Generate Logic for Future GPA Predictions
# Next Semester GPA is likely correlated with Previous GPA and current trend
# Formula: 0.7 * Previous_GPA + 0.3 * CGPA + random noise
next_gpa_data = (0.6 * previous_gpa_data) + (0.4 * cgpa_data) + np.random.normal(0, 0.3, n_samples)
next_gpa_data = np.clip(next_gpa_data, 0.0, 10.0)

# Next CGPA is the new average. Assuming this is roughly the 4th or 5th semester on average.
# New CGPA = (Current CGPA * N + Next GPA) / (N + 1) -> Let's assume N=5 approx.
next_cgpa_data = ((cgpa_data * 5) + next_gpa_data) / 6
next_cgpa_data = np.clip(next_cgpa_data, 0.0, 10.0)


# Create DataFrame
df = pd.DataFrame({
    'CGPA': cgpa_data,
    'Previous_GPA': previous_gpa_data,
    'Pass': labels,
    'Next_GPA': next_gpa_data,
    'Next_CGPA': next_cgpa_data
})

print(f"Dataset created with {n_samples} samples.")

# 2. Preprocessing
X = df[['CGPA', 'Previous_GPA']]
y_pass = df['Pass']
y_next_gpa = df['Next_GPA']
y_next_cgpa = df['Next_CGPA']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Model Training

# A. Pass Probability Model (Classification)
print("Training Pass Probability Model...")
pass_model = LogisticRegression()
pass_model.fit(X_scaled, y_pass)

# B. Next Semester GPA Model (Regression)
print("Training Next Semester GPA Model...")
gpa_model = LinearRegression()
gpa_model.fit(X_scaled, y_next_gpa)

# C. Next CGPA Model (Regression)
print("Training Next CGPA Model...")
cgpa_model = LinearRegression()
cgpa_model.fit(X_scaled, y_next_cgpa)

# 4. Save Models and Scaler
print("Saving all models and scaler to disk...")
joblib.dump(pass_model, 'model_pass.pkl')
joblib.dump(gpa_model, 'model_gpa.pkl')
joblib.dump(cgpa_model, 'model_cgpa.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Training complete. Artifacts saved: model_pass.pkl, model_gpa.pkl, model_cgpa.pkl, scaler.pkl")
