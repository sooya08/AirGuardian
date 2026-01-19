# Air Quality Index (AQI) Prediction System

## Overview
This project is a web-based Air Quality Index (AQI) Prediction System. It uses Machine Learning (Random Forest & Linear Regression) to predict AQI levels based on pollutant factors and classifies the air quality into categories (Good, Moderate, Poor, Very Poor).

## Features
- **Data Preprocessing**: Handling missing values and noise.
- **Machine Learning**: Training models using Scikit-Learn.
- **Prediction**: Predict AQI based on PM2.5, PM10, CO, NO2, SO2, O3, Temperature, and Humidity.
- **Web Dashboard**: Interactive UI built with Flask, HTML, CSS, and Chart.js for data visualization.

## Project Structure
- `app.py`: Main Flask application.
- `train_model.py`: Script to train the ML models.
- `data_generator.py`: Script to generate synthetic training data (for demonstration).
- `models/`: Directory storing trained models.
- `static/`: CSS and JS files.
- `templates/`: HTML templates.

## specific Setup Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate data and train the model:
   ```bash
   python data_generator.py
   python train_model.py
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Open your browser at `http://localhost:5000`.

## Tech Stack
- **Frontend**: HTML5, CSS3, JavaScript (Chart.js optional).
- **Backend**: Python (Flask).
- **ML**: Scikit-learn, Pandas, NumPy.
