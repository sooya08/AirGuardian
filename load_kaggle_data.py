import pandas as pd
import os

def load_kaggle_data(filepath='archive/city_day.csv'):
    """
    Loads and preprocesses the Kaggle Air Quality Data in India dataset.
    expected filepath: 'archive/city_day.csv' relative to project root,
    or absolute path.
    """
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        return None

    print(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return None

    # Relevant columns for the model
    # Note: excluding Temperature and Humidity as they are not in this dataset
    feature_cols = ['PM2.5', 'PM10', 'CO', 'NO2', 'SO2', 'O3']
    target_col = 'AQI'
    
    required_cols = feature_cols + [target_col]

    # Check if columns exist
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns in dataset: {missing_cols}")
        return None

    # Select only relevant columns
    df_filtered = df[required_cols].copy()

    # Drop rows with NaN values in these specific columns
    # We want real training data, so dropping incomplete rows is better than guessing for now
    initial_len = len(df_filtered)
    df_filtered.dropna(inplace=True)
    final_len = len(df_filtered)

    print(f"Data loaded. Rows before cleaning: {initial_len}, after dropping NaNs: {final_len}")

    return df_filtered

if __name__ == "__main__":
    # Test run
    df = load_kaggle_data()
    if df is not None:
        print(df.head())
        print(df.describe())
