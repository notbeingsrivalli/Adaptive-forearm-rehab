from flask import Flask, jsonify
import pandas as pd
import joblib
import os

app = Flask(_name_)
BASE_PATH = os.path.dirname(os.path.abspath(_file_))

# Load model & components
model = joblib.load(os.path.join(BASE_PATH, 'random_forest_model.joblib'))
scaler = joblib.load(os.path.join(BASE_PATH, 'scaler.joblib'))
label_encoder = joblib.load(os.path.join(BASE_PATH, 'label_encoder_Current Difficulty Level.joblib'))

# Sensor-only columns
sensor_cols = [
    'Velostat Index (V)', 'Velostat Middle (V)', 'Velostat Ring (V)',
    'Velostat Little (V)', 'Velostat Thumb (V)',
    'FSR Readings (N)', 'Accelerometer Output (g)', 'Gyroscope Output (deg/s)'
]

@app.route('/predict_from_excel', methods=['GET'])
def predict_from_excel():
    try:
        # Load Excel
        df = pd.read_excel(os.path.join(BASE_PATH, 'sensor_log.xlsx'), engine='openpyxl')

        # Extract only rows with valid sensor data
        sensor_df = df[sensor_cols].dropna()
        if sensor_df.empty:
            return jsonify({'error': 'No valid sensor rows'}), 400

        # Compute features
        features = {
            'mean': sensor_df.mean().mean(),
            'std': sensor_df.std().mean(),
            'min': sensor_df.min().min(),
            'max': sensor_df.max().max()
        }

        # Get final row with game stats
        last_row = df.iloc[-1]
        for col in ['Time Taken (s)', 'Success Rate (%)', 'Current Difficulty Level']:
            if pd.isnull(last_row[col]):
                return jsonify({'error': f'Missing {col} in final row'}), 400

        features['Time taken (s)'] = last_row['Time Taken (s)']
        features['Success Rate (%)'] = last_row['Success Rate (%)']
        features['Current Difficulty Level'] = last_row['Current Difficulty Level']

        # Create DataFrame
        input_df = pd.DataFrame([features])

        # Encode label
        input_df['Current Difficulty Level'] = label_encoder.transform(input_df['Current Difficulty Level'])

        # Scale
        scaled_input = scaler.transform(input_df)

        # Predict
        prediction = model.predict(scaled_input)
        predicted_level = label_encoder.inverse_transform(prediction)[0]

        return jsonify({'predicted_level': predicted_level})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if _name_ == '_main_':
    app.run(debug=True)