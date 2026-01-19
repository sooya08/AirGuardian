from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load Model
MODEL_PATH = 'models/rf_model.pkl'
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        print("Model not found. Please train the model first.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model
    if not model:
        load_model()
        if not model:
            return jsonify({'success': False, 'error': 'Model not trained.'})

    try:
        data = request.json
        # Extract features in correct order
        # Extract features in correct order
        features = [
            float(data['PM2.5']),
            float(data['PM10']),
            float(data['CO']),
            float(data['NO2']),
            float(data['SO2']),
            float(data['O3'])
        ]
        
        # Reshape for prediction
        input_data = np.array([features])
        prediction = model.predict(input_data)[0]
        
        # Classify AQI
        category = classify_aqi(prediction)
        
        return jsonify({
            'success': True,
            'aqi': prediction,
            'category': category,
            'inputs': data
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def classify_aqi(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 200:
        return "Poor"
    else:
        return "Very Poor"

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)
