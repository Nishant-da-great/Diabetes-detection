
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

df = pd.read_csv('diabetes_dataset.csv')

# Keep only the features your app will use
X = df[['Age','BMI','Glucose','LDL','HDL','Triglycerides','FamilyHistory','Hypertension']]
y = df['Outcome']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Save model & scaler
joblib.dump(model, 'model_dumped.joblib')
joblib.dump(scaler, 'scaler_dumped.joblib')

# Debug: check shapes
print("X_train shape:", X_train_scaled.shape)  # should be (num_samples, 8)
print("X_test shape:", X_test_scaled.shape)    # should be (num_samples, 8)
