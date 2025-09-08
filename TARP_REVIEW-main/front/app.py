import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pickle
from flask import Flask, request, render_template
from datetime import datetime, timedelta
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class ImprovedWeatherTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, d_model=128, nhead=4, num_layers=4, dropout_rate=0.2):
        super(ImprovedWeatherTransformer, self).__init__()
        self.input_fc = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )
        self.positional_encoding = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model, dropout=dropout_rate,
            batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layers = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model // 2, output_dim)
        )

    def forward(self, x):
        x = self.input_fc(x)
        x = x.unsqueeze(1)
        x = self.positional_encoding(x)
        x = self.transformer(x)
        x = x.squeeze(1)
        x = self.output_layers(x)
        return x

# Load model and scalers
with open('weather_model_data.pkl', 'rb') as f:
    model_data = pickle.load(f)

scaler_X = model_data['scaler_X']
scaler_y = model_data['scaler_y']
features = model_data['features']
targets = model_data['targets']
model_params = model_data['model_params']

model = ImprovedWeatherTransformer(**model_params)
model.load_state_dict(torch.load('best_weather_model.pth'))
model.eval()

# Load dataset for latest data
data = pd.read_csv("weather-prediction.csv")
data["datetime"] = pd.to_datetime(data["datetime"])

# Check if sunrise and sunset exist for day_length
has_day_length = 'sunrise' in data.columns and 'sunset' in data.columns
if has_day_length:
    data['sunrise'] = pd.to_datetime(data['sunrise'])
    data['sunset'] = pd.to_datetime(data['sunset'])
    data['day_length'] = (data['sunset'] - data['sunrise']).dt.total_seconds() / 3600

# Initialize Flask app
app = Flask(__name__)

def prepare_input(start_date_str=None, days=6):
    """Prepare input features for prediction for the next 6 days."""
    if start_date_str:
        try:
            start_date = pd.to_datetime(start_date_str)
        except:
            start_date = datetime.now()
    else:
        start_date = datetime.now()

    predictions = []
    input_data = []
    last_rows = data.tail(3).sort_values('datetime')

    for i in range(days):
        date = start_date + timedelta(days=i)
        row = {
            'year': date.year,
            'month': date.month,
            'day': date.day,
            'dayofweek': date.weekday(),
            'dayofyear': date.timetuple().tm_yday,
            'quarter': (date.month - 1) // 3 + 1,
            'is_weekend': 1 if date.weekday() >= 5 else 0,
            'month_sin': np.sin(2 * np.pi * date.month / 12),
            'month_cos': np.cos(2 * np.pi * date.month / 12),
            'day_sin': np.sin(2 * np.pi * date.timetuple().tm_yday / 365),
            'day_cos': np.cos(2 * np.pi * date.timetuple().tm_yday / 365),
        }

        if has_day_length and 'day_length' in features:
            row['day_length'] = data['day_length'].iloc[-1] if not data['day_length'].empty else data['day_length'].mean()

        for target in targets:
            for lag in range(1, 4):
                key = f'{target}_lag{lag}'
                if key in features:
                    if i == 0:
                        if len(last_rows) >= lag:
                            row[key] = last_rows[target].iloc[-lag]
                        else:
                            row[key] = data[target].mean()
                    else:
                        lag_idx = i - lag
                        row[key] = predictions[lag_idx][target] if lag_idx >= 0 else last_rows[target].iloc[-1] if len(last_rows) > 0 else data[target].mean()

        input_df = pd.DataFrame([row])
        for f in features:
            if f not in input_df.columns:
                input_df[f] = data[f].mean() if f in data.columns else 0
        input_df = input_df[features]
        input_scaled = scaler_X.transform(input_df)
        input_data.append(input_scaled)

        with torch.no_grad():
            input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
            pred_scaled = model(input_tensor).numpy()
            pred_actual = scaler_y.inverse_transform(pred_scaled)[0]
            predictions.append({target: round(val, 2) for target, val in zip(targets, pred_actual)})

    # Add dates to predictions
    for i, pred in enumerate(predictions):
        pred['date'] = (start_date + timedelta(days=i)).strftime('%Y-%m-%d')

    return predictions

@app.route('/', methods=['GET', 'POST'])
def home():
    predictions = None
    error = None
    location = "Vellore"  # Replace with your village name
    
    # Get start_date from query parameters (for calendar)
    start_date = request.args.get('start_date')
    
    try:
        # Use the selected date if provided, otherwise use current date
        predictions = prepare_input(start_date, days=6)
        
        # Preprocess data for the template
        dates = [pred['date'] for pred in predictions]
        
        # Convert NumPy float32 to Python float
        temperatures = [float(pred['tempmax']) for pred in predictions]
        
    except Exception as e:
        error = f"Error: {str(e)}"
        # If there's an error with the selected date, fall back to current date
        if start_date:
            predictions = prepare_input(None, days=6)
            dates = [pred['date'] for pred in predictions]
            temperatures = [float(pred['tempmax']) for pred in predictions]

    return render_template('index.html', predictions=predictions, dates=dates, 
                          temperatures=temperatures, error=error, location=location)
                          
if __name__ == '__main__':
    app.run(debug=True)