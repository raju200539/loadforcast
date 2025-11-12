# train_lstm_visual.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

# 1. Load Data
df = pd.read_csv("ekpc_usage.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.sort_values('Datetime')

# 2. Create Lag Features (t-3, t-2, t-1)
df['Lag1'] = df['EKPC_MW'].shift(1)
df['Lag2'] = df['EKPC_MW'].shift(2)
df['Lag3'] = df['EKPC_MW'].shift(3)
df = df.dropna().reset_index(drop=True)

# 3. Prepare Data for LSTM
X = df[['Lag3', 'Lag2', 'Lag1']].values
y = df['EKPC_MW'].values
X = X.reshape((X.shape[0], X.shape[1], 1))  # [samples, timesteps, features]

# 4. Train/Test Split (80/20)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# 5. Build LSTM Model
model = Sequential([
    LSTM(50, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])),
    Dense(1)
])
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# 6. Train Model and Record History
history = model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1, validation_split=0.1)

# 7. Evaluate Model
y_pred = model.predict(X_test)
mae = np.mean(np.abs(y_test - y_pred.flatten()))
r2 = 1 - np.sum((y_test - y_pred.flatten())**2) / np.sum((y_test - np.mean(y_test))**2)
print(f"\nMean Absolute Error: {mae:.2f}")
print(f"R² Score: {r2:.2f}")

# 8. Plot Training Loss
plt.figure(figsize=(10,5))
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
plt.title("LSTM Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# 9. Plot Actual vs Predicted Load
plt.figure(figsize=(12,5))
plt.plot(y_test[:200], label='Actual Load', color='blue')
plt.plot(y_pred[:200], label='Predicted Load', color='red')
plt.title("Actual vs Predicted Load (Test Data)")
plt.xlabel("Time Steps (hours)")
plt.ylabel("Load (MW)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# 10. Save Trained Model
model.save("ekpc_lstm_model.h5")
print("\nModel saved as ekpc_lstm_model.h5")
