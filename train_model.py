# train_model.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report, accuracy_score
)
import joblib

# Load dataset
df = pd.read_excel("forearm_rehab_1000_patients.xlsx")

# Drop rows with missing target
df = df.dropna(subset=["Next Difficulty Action Label"])

# Fill missing numeric values with column means
df.fillna(df.mean(numeric_only=True), inplace=True)

# Encode categorical features
difficulty_encoder = LabelEncoder()
df["Current Difficulty Encoded"] = difficulty_encoder.fit_transform(df["Current Difficulty Level"])

target_encoder = LabelEncoder()
df["Next Action Encoded"] = target_encoder.fit_transform(df["Next Difficulty Action Label"])

# Define feature and target columns
feature_columns = [
    'Velostat Index (V)', 'Velostat Middle (V)', 'Velostat Ring (V)',
    'Velostat Little (V)', 'Velostat Thumb (V)', 'FSR Readings (N)',
    'Accelerometer Output (g)', 'Gyroscope Output (deg/s)',
    'Time taken (s)', 'Success Rate (%)', 'Current Difficulty Encoded'
]
X = df[feature_columns]
y = df["Next Action Encoded"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions and evaluation
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n🎯 Accuracy:", round(acc, 4))
print("\n📋 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_encoder.classes_)
plt.figure(figsize=(8, 6))
disp.plot(cmap='Blues', values_format='d')
plt.title(f"Confusion Matrix (Accuracy = {acc:.2f})")
plt.show()

# Accuracy vs number of estimators
train_accuracies = []
test_accuracies = []
n_estimators_range = range(10, 210, 10)

for n in n_estimators_range:
    temp_model = RandomForestClassifier(n_estimators=n, random_state=42)
    temp_model.fit(X_train, y_train)
    train_accuracies.append(temp_model.score(X_train, y_train))
    test_accuracies.append(temp_model.score(X_test, y_test))

# Plot accuracy curve
plt.figure(figsize=(10, 6))
plt.plot(n_estimators_range, train_accuracies, label='Train Accuracy', marker='o')
plt.plot(n_estimators_range, test_accuracies, label='Test Accuracy', marker='s')
plt.title('Random Forest Accuracy vs Number of Trees')
plt.xlabel('Number of Estimators (Trees)')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Save model and encoders
joblib.dump(model, "random_forest_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(difficulty_encoder, "difficulty_encoder.pkl")
joblib.dump(target_encoder, "target_encoder.pkl")
