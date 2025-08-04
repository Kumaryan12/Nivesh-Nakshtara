import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Load the trained model (no need to compile for inference)
model = tf.keras.models.load_model('models/hybrid_model.h5', compile=False)

# Load the combined features data
df = pd.read_csv(r'C:\Users\Aryan\nivesh_nak\data\processed\combined_features.csv', parse_dates=['Date'])

# === Select input features ===
features = ['Return', 'MA5', 'MA10', 'RSI']
sentiment = ['Sentiment_Score']
target = ['Close']

# === Initialize scalers (should ideally load the ones used during training) ===
scaler_x = MinMaxScaler()
scaler_sentiment = MinMaxScaler()
scaler_y = MinMaxScaler()

# Fit scalers on all available data (if you saved them earlier, load instead)
X_features = scaler_x.fit_transform(df[features])
X_sentiment = scaler_sentiment.fit_transform(df[sentiment])
y = scaler_y.fit_transform(df[target])  # Only for inverse transform (optional)

# === Create sequences ===
def create_sequences(X1, X2, y, time_steps=10):
    X1_seq, X2_seq, y_seq = [], [], []
    for i in range(len(X1) - time_steps):
        X1_seq.append(X1[i:i+time_steps])
        X2_seq.append(X2[i+time_steps])
        y_seq.append(y[i+time_steps])
    return np.array(X1_seq), np.array(X2_seq), np.array(y_seq)

X1_seq, X2_seq, y_seq = create_sequences(X_features, X_sentiment, y, time_steps=10)

# === Predict ===
predictions = model.predict([X1_seq, X2_seq])
predicted_close = scaler_y.inverse_transform(predictions)

# === Prepare result DataFrame ===
df_pred = df.iloc[10:].copy()  # Align with sequences
df_pred['Predicted_Close'] = predicted_close.flatten()

# === Plot ===
plt.figure(figsize=(12, 6))
plt.plot(df_pred['Date'], df_pred['Close'], label='Actual Close Price')
plt.plot(df_pred['Date'], df_pred['Predicted_Close'], label='Predicted Close Price')
plt.legend()
plt.title('Actual vs Predicted Stock Prices')
plt.grid(True)
plt.show()

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Calculate metrics
rmse = np.sqrt(mean_squared_error(df_pred['Close'], df_pred['Predicted_Close']))
mae = mean_absolute_error(df_pred['Close'], df_pred['Predicted_Close'])
r2 = r2_score(df_pred['Close'], df_pred['Predicted_Close'])

# Plot
plt.figure(figsize=(12, 6))
plt.plot(df_pred['Date'], df_pred['Close'], label='Actual Close Price')
plt.plot(df_pred['Date'], df_pred['Predicted_Close'], label='Predicted Close Price')
plt.legend()
plt.title('Actual vs Predicted Stock Prices')

# Add metrics to plot
plt.text(0.01, 0.01,
         f'RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nR²: {r2:.4f}',
         transform=plt.gca().transAxes,
         fontsize=10,
         bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.5'))

plt.grid(True)
plt.show()
