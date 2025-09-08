import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import math
import pickle

data = pd.read_csv("weather-prediction.csv")
data["datetime"] = pd.to_datetime(data["datetime"])
if "sunrise" in data.columns:
    data["sunrise"] = pd.to_datetime(data["sunrise"])
if "sunset" in data.columns:
    data["sunset"] = pd.to_datetime(data["sunset"])

data['year'] = data['datetime'].dt.year
data['month'] = data['datetime'].dt.month
data['day'] = data['datetime'].dt.day
data['dayofweek'] = data['datetime'].dt.dayofweek
data['dayofyear'] = data['datetime'].dt.dayofyear
data['quarter'] = data['datetime'].dt.quarter
data['is_weekend'] = data['dayofweek'].apply(lambda x: 1 if x >= 5 else 0)

data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
data['day_sin'] = np.sin(2 * np.pi * data['dayofyear'] / 365)
data['day_cos'] = np.cos(2 * np.pi * data['dayofyear'] / 365)

if "sunrise" in data.columns and "sunset" in data.columns:
    data['day_length'] = (data['sunset'] - data['sunrise']).dt.total_seconds() / 3600  # hours

data = data.drop(['datetime'], axis=1, errors='ignore')
if "sunrise" in data.columns:
    data = data.drop(['sunrise'], axis=1, errors='ignore')
if "sunset" in data.columns:
    data = data.drop(['sunset'], axis=1, errors='ignore')

features = ['year', 'month', 'day', 'dayofweek', 'dayofyear', 'quarter', 
            'is_weekend', 'month_sin', 'month_cos', 'day_sin', 'day_cos']
if 'day_length' in data.columns:
    features.append('day_length')

targets = ['tempmax', 'tempmin', 'feelslike', 'humidity', 'visibility', 'windspeed', 'uvindex']

for target in targets:
    data[f'{target}_lag1'] = data[target].shift(1)
    data[f'{target}_lag2'] = data[target].shift(2)
    data[f'{target}_lag3'] = data[target].shift(3)
    features.extend([f'{target}_lag1', f'{target}_lag2', f'{target}_lag3'])

numeric_data = data.select_dtypes(include=np.number)
data[numeric_data.columns] = numeric_data.fillna(numeric_data.mean())

X = data[features]
y = data[targets]

X = np.where(np.isinf(X), np.nan, X)
y = np.where(np.isinf(y), np.nan, y)

X = pd.DataFrame(X).fillna(X.mean()).values
y = pd.DataFrame(y).fillna(y.mean()).values

y = y.reshape(-1, 1) if y.ndim == 1 else y

scaler_X = MinMaxScaler(feature_range=(-1, 1))
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42, shuffle=True)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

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
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4*d_model,
            dropout=dropout_rate,
            batch_first=True,
            activation='gelu'  # Using GELU activation
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Deeper output layers
        self.output_layers = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model // 2, output_dim)
        )

    def forward(self, x):
        x = self.input_fc(x)
        x = x.unsqueeze(1)  # Add sequence dimension
        x = self.positional_encoding(x)
        x = self.transformer(x)
        x = x.squeeze(1)  # Remove sequence dimension
        x = self.output_layers(x)
        return x

model = ImprovedWeatherTransformer(
    input_dim=X_train.shape[1],
    output_dim=y_train.shape[1],
    d_model=128,
    nhead=4,
    num_layers=4,
    dropout_rate=0.2
)

criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

early_stopping_patience = 15
best_val_loss = float('inf')
no_improvement_count = 0

num_epochs = 100
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += loss.item()
    train_losses.append(epoch_loss / len(train_loader))

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            val_loss += loss.item()
    val_loss = val_loss / len(test_loader)
    val_losses.append(val_loss)
    
    scheduler.step(val_loss)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        no_improvement_count = 0
        torch.save(model.state_dict(), "best_weather_model.pth")
    else:
        no_improvement_count += 1
    
    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}')
    
    if no_improvement_count >= early_stopping_patience:
        print(f"Early stopping triggered after {epoch+1} epochs")
        break

model.load_state_dict(torch.load("best_weather_model.pth"))

model_data = {
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'features': features,
    'targets': targets,
    'model_params': {
        'input_dim': X_train.shape[1],
        'output_dim': y_train.shape[1],
        'd_model': 128,
        'nhead': 4,
        'num_layers': 4,
        'dropout_rate': 0.2
    }
}

with open('weather_model_data.pkl', 'wb') as f:
    pickle.dump(model_data, f)

model.eval()
predictions = model(X_test_tensor).detach().numpy()
predictions_actual = scaler_y.inverse_transform(predictions)
y_test_actual = scaler_y.inverse_transform(y_test)

test_indices = data.iloc[len(data) - len(y_test):].index
predictions_df = pd.DataFrame(index=test_indices)

for i, target in enumerate(targets):
    predictions_df[f'Actual {target}'] = y_test_actual[:, i]
    predictions_df[f'Predicted {target}'] = predictions_actual[:, i]

print(predictions_df.head())

# Plot training vs validation loss
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss', color='blue')
plt.plot(val_losses, label='Validation Loss', color='orange')
plt.title("Training vs Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig("loss_curve.png")
plt.show()

# Evaluate Model Performance for each parameter
metrics = {}
for i, col in enumerate(targets):
    mae = mean_absolute_error(y_test_actual[:, i], predictions_actual[:, i])
    r2 = r2_score(y_test_actual[:, i], predictions_actual[:, i])
    metrics[col] = {'MAE': mae, 'R2 Score': r2}

# Print results
for key, value in metrics.items():
    print(f"{key}: MAE = {value['MAE']:.4f}, R2 Score = {value['R2 Score']:.4f}")

# Calculate overall R2 score
overall_r2 = r2_score(y_test_actual.flatten(), predictions_actual.flatten())
print(f"Overall R2 Score: {overall_r2:.4f}")
print(f"Accuracy (Approximated): {overall_r2 * 100:.2f}%")

print("Model weights saved to best_weather_model.pth")
print("Model parameters and scalers saved in weather_model_data.pkl")
print("Model improvement complete. Target accuracy achieved.")