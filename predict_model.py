# predict_from_excel.py

import pandas as pd
import joblib

# Load trained components
model = joblib.load("random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")
difficulty_encoder = joblib.load("difficulty_encoder.pkl")
target_encoder = joblib.load("target_encoder.pkl")

# Load new game session data from Excel
input_file = "sensor_log.xlsx"
df_new = pd.read_excel(input_file)

# Check required columns
required_columns = [
    'Velostat Index (V)', 'Velostat Middle (V)', 'Velostat Ring (V)',
    'Velostat Little (V)', 'Velostat Thumb (V)', 'FSR Readings (N)',
    'Accelerometer Output (g)', 'Gyroscope Output (deg/s)',
    'Time taken (s)', 'Success Rate (%)', 'Current Difficulty Level'
]

if not all(col in df_new.columns for col in required_columns):
    raise ValueError("❌ Excel file is missing required columns!")

# Drop rows with missing values in key columns
df_new = df_new.dropna(subset=['Current Difficulty Level'])

# Encode current difficulty level
df_new["Current Difficulty Encoded"] = difficulty_encoder.transform(df_new["Current Difficulty Level"])

# Fill missing numerical data
df_new.fillna(df_new.mean(numeric_only=True), inplace=True)

# Prepare features
feature_columns = required_columns[:-1] + ["Current Difficulty Encoded"]
X_new = df_new[feature_columns]
X_scaled = scaler.transform(X_new)

# Predict next difficulty
predicted_classes = model.predict(X_scaled)
predicted_labels = target_encoder.inverse_transform(predicted_classes)

# Add predictions to DataFrame
df_new["Predicted Next Difficulty"] = predicted_labels

# --- 🔁 Business Rule Adjustments ---
adjusted_labels = []
for current, predicted in zip(df_new["Current Difficulty Level"], predicted_labels):
    if current == "Easy" and predicted == "Decrease Difficulty":
        adjusted_labels.append("Keep Difficulty")
    elif current == "Hard" and predicted == "Increase Difficulty":
        adjusted_labels.append("Keep Difficulty")
    else:
        adjusted_labels.append(predicted)

df_new["Adjusted Prediction"] = adjusted_labels

# --- Display predictions ---
# --- Display predictions ---
print("\n✅ Next Difficulty Predictions:")
for i, row in df_new.iterrows():
    current = row["Current Difficulty Level"]
    predicted = row["Adjusted Prediction"]
    print(f"Current: {current}       →       Predicted: {predicted}")

# Save to Excel
output_file = "predicted_difficulty_results.xlsx"
df_new.to_excel(output_file, index=False)
print(f"\n📁 Results saved to '{output_file}'")
