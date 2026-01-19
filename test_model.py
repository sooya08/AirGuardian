import unittest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
import sys
import tempfile
import shutil

# Import from project modules
# Helper function for generating test data
def generate_synthetic_data(num_samples=100):
    np.random.seed(42)
    # Generate random values for pollutants
    pm25 = np.random.uniform(10, 300, num_samples)
    pm10 = np.random.uniform(20, 400, num_samples)
    co = np.random.uniform(0.1, 50, num_samples)
    no2 = np.random.uniform(1, 200, num_samples)
    so2 = np.random.uniform(1, 100, num_samples)
    o3 = np.random.uniform(1, 200, num_samples)
    
    # Calculate a synthetic AQI 
    aqi_score = (
        0.4 * pm25 + 
        0.3 * pm10 + 
        2.0 * co + 
        0.5 * no2 + 
        0.5 * so2 + 
        0.6 * o3 
    )
    aqi_score = aqi_score + np.random.normal(0, 20, num_samples)
    aqi_score = np.clip(aqi_score, 0, 500)
    
    data = pd.DataFrame({
        'PM2.5': pm25,
        'PM10': pm10,
        'CO': co,
        'NO2': no2,
        'SO2': so2,
        'O3': o3,
        'AQI': aqi_score
    })
    return data


class TestModelTraining(unittest.TestCase):
    """Test cases for model training functionality"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures before running tests"""
        # Create temporary directory for test models
        cls.test_dir = tempfile.mkdtemp()
        
        # Generate test data
        cls.data = generate_synthetic_data()
        cls.features = ['PM2.5', 'PM10', 'CO', 'NO2', 'SO2', 'O3']
        cls.target = 'AQI'
        
        # Ensure data only has the features we want, even if generator produces more
        cls.X = cls.data[cls.features]
        cls.y = cls.data[cls.target]
    
    @classmethod
    def tearDownClass(cls):
        """Clean up after all tests"""
        # Remove temporary directory
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)
    
    def test_data_loading(self):
        """Test that data is loaded correctly"""
        self.assertIsInstance(self.data, pd.DataFrame)
        self.assertGreater(len(self.data), 0)
        self.assertTrue(all(col in self.data.columns for col in self.features))
        self.assertIn(self.target, self.data.columns)
    
    def test_feature_dimensions(self):
        """Test that features have correct dimensions"""
        self.assertEqual(self.X.shape[1], len(self.features))
        self.assertEqual(len(self.X), len(self.y))
    
    def test_no_missing_values(self):
        """Test that there are no missing values in features and target"""
        self.assertEqual(self.X.isnull().sum().sum(), 0)
        self.assertEqual(self.y.isnull().sum(), 0)
    
    def test_target_value_range(self):
        """Test that AQI values are in a reasonable range"""
        self.assertTrue((self.y >= 0).all())
        self.assertTrue((self.y <= 500).all())  # Reasonable AQI range
    
    def test_random_forest_training(self):
        """Test Random Forest model training"""
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        
        # Test that model is fitted
        self.assertTrue(hasattr(rf_model, 'estimators_'))
        
        # Test predictions
        preds = rf_model.predict(X_test)
        self.assertEqual(len(preds), len(y_test))
        self.assertTrue((preds >= 0).all())  # AQI should be positive
        
        # Test model performance
        mae = mean_absolute_error(y_test, preds)
        self.assertGreater(mae, 0)
        self.assertLess(mae, 100)  # MAE should be reasonable
    
    def test_linear_regression_training(self):
        """Test Linear Regression model training"""
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        
        # Test that model is fitted
        self.assertTrue(hasattr(lr_model, 'coef_'))
        self.assertTrue(hasattr(lr_model, 'intercept_'))
        
        # Test predictions
        preds = lr_model.predict(X_test)
        self.assertEqual(len(preds), len(y_test))
        
        # Test model performance
        r2 = r2_score(y_test, preds)
        self.assertGreater(r2, -1)  # R2 can be negative, but not too negative
    
    def test_model_saving_and_loading(self):
        """Test that models can be saved and loaded correctly"""
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        # Train model
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        original_preds = model.predict(X_test)
        
        # Save model
        model_path = os.path.join(self.test_dir, 'test_model.pkl')
        joblib.dump(model, model_path)
        self.assertTrue(os.path.exists(model_path))
        
        # Load model
        loaded_model = joblib.load(model_path)
        loaded_preds = loaded_model.predict(X_test)
        
        # Test that predictions are identical
        np.testing.assert_array_almost_equal(original_preds, loaded_preds)


class TestModelPrediction(unittest.TestCase):
    """Test cases for model prediction functionality"""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures for prediction tests"""
        cls.features = ['PM2.5', 'PM10', 'CO', 'NO2', 'SO2', 'O3']
        cls.test_input = np.array([[
            35.0,   # PM2.5
            60.0,   # PM10
            0.8,    # CO
            45.0,   # NO2
            15.0,   # SO2
            60.0    # O3
        ]])
    
    def test_single_prediction(self):
        """Test single instance prediction"""
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        
        # Generate small training data
        X_train = self.test_input
        y_train = np.array([75.0])
        
        model.fit(X_train, y_train)
        prediction = model.predict(self.test_input)
        
        self.assertEqual(len(prediction), 1)
        self.assertIsInstance(prediction[0], (float, np.floating))
    
    def test_prediction_consistency(self):
        """Test that identical inputs produce identical predictions"""
        from sklearn.model_selection import train_test_split
        
        data = generate_synthetic_data()
        features = ['PM2.5', 'PM10', 'CO', 'NO2', 'SO2', 'O3']
        X = data[features]
        y = data['AQI']
        
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        pred1 = model.predict(self.test_input)
        pred2 = model.predict(self.test_input)
        
        np.testing.assert_array_equal(pred1, pred2)
    
    def test_batch_prediction(self):
        """Test batch prediction with multiple instances"""
        from sklearn.model_selection import train_test_split
        
        data = generate_synthetic_data()
        features = ['PM2.5', 'PM10', 'CO', 'NO2', 'SO2', 'O3']
        X = data[features]
        y = data['AQI']
        
        X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        # Test batch prediction
        batch_size = min(5, len(X_test))
        predictions = model.predict(X_test.iloc[:batch_size])
        
        self.assertEqual(len(predictions), batch_size)
        self.assertTrue((predictions >= 0).all())


class TestAQIClassification(unittest.TestCase):
    """Test cases for AQI classification logic"""
    
    def classify_aqi(self, aqi):
        """AQI classification function (same as in app.py)"""
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Moderate"
        elif aqi <= 200:
            return "Poor"
        else:
            return "Very Poor"
    
    def test_good_classification(self):
        """Test classification of good air quality"""
        self.assertEqual(self.classify_aqi(25), "Good")
        self.assertEqual(self.classify_aqi(50), "Good")
    
    def test_moderate_classification(self):
        """Test classification of moderate air quality"""
        self.assertEqual(self.classify_aqi(75), "Moderate")
        self.assertEqual(self.classify_aqi(100), "Moderate")
    
    def test_poor_classification(self):
        """Test classification of poor air quality"""
        self.assertEqual(self.classify_aqi(150), "Poor")
        self.assertEqual(self.classify_aqi(200), "Poor")
    
    def test_very_poor_classification(self):
        """Test classification of very poor air quality"""
        self.assertEqual(self.classify_aqi(250), "Very Poor")
        self.assertEqual(self.classify_aqi(500), "Very Poor")
    
    def test_boundary_values(self):
        """Test boundary values for classifications"""
        self.assertEqual(self.classify_aqi(50), "Good")
        self.assertEqual(self.classify_aqi(100), "Moderate")
        self.assertEqual(self.classify_aqi(200), "Poor")


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
