import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
import sys

# Try to load Kaggle data first
try:
    from load_kaggle_data import load_kaggle_data
    print("Attempting to load Kaggle dataset from archive...")
    data = load_kaggle_data()
except ImportError:
    data = None

if data is None:
    print("Error: Kaggle dataset not found or failed to load.")
    print("Please ensure 'archive/city_day.csv' exists.")
    sys.exit(1)

# Updated features list (Removed Temperature, Humidity)
features = ['PM2.5', 'PM10', 'CO', 'NO2', 'SO2', 'O3']
target = 'AQI'

print(f"Using features: {features}")
X = data[features]
y = data[target]

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
print("Training Random Forest...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
print(f"Random Forest MAE: {mean_absolute_error(y_test, rf_preds):.2f}")
print(f"Random Forest R2: {r2_score(y_test, rf_preds):.2f}")

# Train Linear Regression
print("Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)
print(f"Linear Regression MAE: {mean_absolute_error(y_test, lr_preds):.2f}")

# Save models
if not os.path.exists('models'):
    os.makedirs('models')

print("Saving models...")
joblib.dump(rf_model, 'models/rf_model.pkl', compress=3)
joblib.dump(lr_model, 'models/lr_model.pkl', compress=3)

print("Done. Models saved in 'models/' directory.")
