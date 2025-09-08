import requests
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import io
from datetime import datetime, timedelta

# --- API Configuration ---
API_KEY = "SK3M2MX6SE39DM7JJA2P2HZAU"  # Replace with your Visual Crossing API Key
LOCATION = "Vellore,India"
CSV_FILE = "weather-prediction.csv"

# --- Fetch Real-Time Weather Data ---
def fetch_weather():
    today = datetime.now().strftime("%Y-%m-%d")  # Current date
    max_date = "2022-01-01"  # Default start date in case CSV is empty or not present

    # Check if the CSV file exists and get the max date
    if os.path.exists(CSV_FILE) and os.path.getsize(CSV_FILE) > 0:
        try:
            existing_data = pd.read_csv(CSV_FILE, parse_dates=["datetime"], dayfirst=True)  # Read and parse datetime
            if not existing_data.empty:
                # Ensure the 'datetime' column is in datetime format
                existing_data["datetime"] = pd.to_datetime(existing_data["datetime"], format='mixed', dayfirst=True, errors='coerce')
                
                # Drop rows with invalid datetime values (if any)
                if existing_data["datetime"].isna().any():
                    print("Warning: Found invalid datetime entries. These will be dropped.")
                    existing_data = existing_data.dropna(subset=["datetime"])
                
                # Get the max date and add 1 day
                max_date = (existing_data["datetime"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        except pd.errors.EmptyDataError:
            print("CSV file is empty. Using default start date.")
    
    # Fetch data from max_date to today
    url =f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/{LOCATION}/{max_date}/{today}?unitGroup=metric&key={API_KEY}"

    response = requests.get(url)
    if response.status_code == 200:
        new_data = pd.read_csv(io.StringIO(response.text))  # Load fetched data into a DataFrame
        return new_data
    else:
        print("Failed to fetch data:", response.text)
        return None

# --- Append Data to CSV ---
def append_to_csv(new_data):
    if new_data is None or new_data.empty:
        print("No new data to append.")
        return
    
    # If the file exists, load it and append new data
    if os.path.exists(CSV_FILE) and os.path.getsize(CSV_FILE) > 0:
        try:
            existing_data = pd.read_csv(CSV_FILE)
            updated_data = pd.concat([existing_data, new_data]).drop_duplicates(subset=["datetime"], keep="last")
        except pd.errors.EmptyDataError:
            print("Warning: Existing CSV file is empty. Writing new data from scratch.")
            updated_data = new_data
    else:
        print("CSV file not found or empty. Creating new file.")
        updated_data = new_data

    # Save the updated data
    updated_data.to_csv(CSV_FILE, index=False)
    print("Data updated successfully.")

# --- Train Prediction Model ---
def train_model():
    if not os.path.exists(CSV_FILE):
        print("CSV file not found.")
        return
    
    df = pd.read_csv(CSV_FILE)

    # Ensure the 'datetime' column is in datetime format
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    # Drop any rows where datetime could not be parsed
    df = df.dropna(subset=["datetime"])

    # Feature Engineering: Extract datetime features
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    df["hour"] = df["datetime"].dt.hour
    df["day"] = df["datetime"].dt.day

    # Select relevant features for the model
    features = [
        "humidity", "windgust", "windspeed", "day_of_week", "month", "hour", "day",
        "precip", "precipprob", "precipcover", "snow", "snowdepth", "sealevelpressure", "cloudcover"
    ]
    target = "temp"

    df = df.dropna(subset=features + [target])  # Remove missing values
    X = df[features]
    y = df[target]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Train the model (RandomForestRegressor)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on test data
    y_pred = model.predict(X_test)

    # Evaluation Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Model Evaluation Report ---")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"R² Score: {r2:.2f}")

    # Save the model and scaler
    joblib.dump(model, "weather_model.pkl")
    joblib.dump(scaler, "scaler.pkl")  # Save the scaler

# --- Main Execution ---
if __name__ == "__main__":
    new_data = fetch_weather()
    if new_data is not None:
        append_to_csv(new_data)  # Store the new data in CSV
        train_model()  # Train the model using the CSV data
    
    # Load trained model
    if os.path.exists("weather_model.pkl"):
        model = joblib.load("weather_model.pkl")
    else:
        print("No trained model found. Exiting.")
        exit()
    
    # Load scaler
    if os.path.exists("scaler.pkl"):
        scaler = joblib.load("scaler.pkl")
    else:
        print("No scaler found. Exiting.")
        exit()
    
    # Load historical data from CSV
    if not os.path.exists(CSV_FILE):
        print("No historical data available for prediction.")
    else:
        df = pd.read_csv(CSV_FILE)
        if df.empty:
            print("No data to make predictions.")
        else:
            # Ensure the 'datetime' column is in datetime format
            df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

            # Feature Engineering: Extract datetime features again for prediction
            df["day_of_week"] = df["datetime"].dt.dayofweek
            df["month"] = df["datetime"].dt.month
            df["hour"] = df["datetime"].dt.hour
            df["day"] = df["datetime"].dt.day

            # Get the latest available data for prediction
            latest_data = df.iloc[-1]  # You can change this to select other data points
            humidity = latest_data['humidity']
            windgust = latest_data['windgust']
            windspeed = latest_data['windspeed']
            precip = latest_data['precip']
            precipprob = latest_data['precipprob']
            precipcover = latest_data['precipcover']
            snow = latest_data['snow']
            snowdepth = latest_data['snowdepth']
            sealevelpressure = latest_data['sealevelpressure']
            cloudcover = latest_data['cloudcover']
            
            # Prepare the input data for prediction
            input_data = np.array([[humidity, windgust, windspeed, latest_data['day_of_week'], latest_data['month'], latest_data['hour'], latest_data['day'],
                                    precip, precipprob, precipcover, snow, snowdepth, sealevelpressure, cloudcover]])
            
            # Scale the input data using the same scaler used during training
            input_data_scaled = scaler.transform(input_data)
            
            # Make prediction
            prediction = model.predict(input_data_scaled)
            print(f"Predicted Temperature: {prediction[0]:.2f}°C")
