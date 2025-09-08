import requests
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

API_KEY = "KGPP8UPXHFE52XEY4R7H4K2V9"  
LOCATION = "Vellore,India"
CSV_FILE = "weather-prediction.csv"

required_columns = [
    "name", "datetime", "tempmax", "tempmin", "temp",
    "feelslikemax", "feelslikemin", "feelslike", "dew", "humidity",
    "precip", "precipprob", "precipcover", "preciptype", "snow", "snowdepth",
    "windgust", "windspeed", "winddir", "sealevelpressure", "cloudcover",
    "visibility", "solarradiation", "solarenergy", "uvindex", "severerisk",
    "sunrise", "sunset", "moonphase", "conditions", "description", "icon",
    "stations", "datetimeEpoch", "pressure", "sunriseEpoch", "sunsetEpoch",
    "source", "hours"
]

def fetch_weather():
    today = datetime.now().strftime("%Y-%m-%d")
    default_start_date = (datetime.today() - timedelta(days=20)).strftime("%Y-%m-%d")
    
    if os.path.exists(CSV_FILE) and os.path.getsize(CSV_FILE) > 0:
        try:
            existing_data = pd.read_csv(CSV_FILE, parse_dates=["datetime"], dayfirst=True)
            if not existing_data.empty:
                existing_data["datetime"] = pd.to_datetime(existing_data["datetime"], errors="coerce")
                existing_data = existing_data.dropna(subset=["datetime"])
                start_date = (existing_data["datetime"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            else:
                start_date = default_start_date
        except Exception as e:
            print("Error reading existing CSV. Using default start date.", e)
            start_date = default_start_date
    else:
        start_date = default_start_date

    print(f"Fetching weather data from {start_date} to {today}...")

    # Construct the API URL.
    url = (
        f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/"
        f"{LOCATION}/{start_date}/{today}?unitGroup=metric&key={API_KEY}&include=days"
    )
    
    if (default_start_date == today):
        print("No new data to fetch.")
        return None
    else:
        response = requests.get(url)
        if response.status_code == 200:
            try:
                data = response.json()
            except json.JSONDecodeError as e:
                print("Error decoding JSON response:", e)
                return None
            
            # Check if the response has a "days" key.
            if "days" not in data:
                print("API response does not contain 'days'.")
                return None

            # Convert the days list to a DataFrame.
            new_data = pd.json_normalize(data["days"])
            
            # Ensure the datetime column is in datetime format.
            if "datetime" in new_data.columns:
                new_data["datetime"] = pd.to_datetime(new_data["datetime"])
            else:
                print("Warning: 'datetime' field not found in API data.")
            
            if "name" not in new_data.columns:
                new_data["name"] = LOCATION
            
            for col in required_columns:
                if col not in new_data.columns:
                    new_data[col] = np.nan
            
            # Reorder the columns to match your dataset.
            new_data = new_data[required_columns]
            return new_data
        else:
            print("Failed to fetch data:", response.text)
            return None

def append_to_csv(new_data):
    if new_data is None or new_data.empty:
        print("No new data to append.")
        return

    if os.path.exists(CSV_FILE) and os.path.getsize(CSV_FILE) > 0:
        try:
            existing_data = pd.read_csv(CSV_FILE)
            existing_data["datetime"] = pd.to_datetime(existing_data["datetime"], errors="coerce")
            combined_data = pd.concat([existing_data, new_data])
            combined_data = combined_data.drop_duplicates(subset=["datetime"], keep="last")
        except Exception as e:
            print("Error reading existing CSV. Overwriting with new data.", e)
            combined_data = new_data
    else:
        combined_data = new_data

    combined_data.to_csv(CSV_FILE, index=False)
    print("Data updated successfully.")

fetch_weather()
append_to_csv(fetch_weather())
