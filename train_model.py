import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Concatenate, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf

# === Load data ===
df = pd.read_csv('data/processed/combined_features.csv', parse_dates=['Date'])

# === Select features ===
features = ['Return', 'MA5', 'MA10', 'RSI']
sentiment = ['Sentiment_Score']
target = ['Close']

# === Normalize ===
scaler_x = MinMaxScaler()
scaler_sentiment = MinMaxScaler()
scaler_y = MinMaxScaler()

X_features = scaler_x.fit_transform(df[features])
X_sentiment = scaler_sentiment.fit_transform(df[sentiment])
y = scaler_y.fit_transform(df[target])

# === Convert to sequences for LSTM ===
def create_sequences(X1, X2, y, time_steps=10):
    X1_seq, X2_seq, y_seq = [], [], []
    for i in range(len(X1) - time_steps):
        X1_seq.append(X1[i:i+time_steps])
        X2_seq.append(X2[i+time_steps])  # Sentiment is not a sequence
        y_seq.append(y[i+time_steps])
    return np.array(X1_seq), np.array(X2_seq), np.array(y_seq)

X1_seq, X2_seq, y_seq = create_sequences(X_features, X_sentiment, y, time_steps=10)

# === Train/test split ===
X1_train, X1_test, X2_train, X2_test, y_train, y_test = train_test_split(
    X1_seq, X2_seq, y_seq, test_size=0.2, random_state=42
)

# === Build model ===
input_stock = Input(shape=(X1_train.shape[1], X1_train.shape[2]))  # (timesteps, features)
x1 = LSTM(64, return_sequences=False)(input_stock)
x1 = Dropout(0.3)(x1)

input_sent = Input(shape=(1,))  # sentiment input
x2 = Dense(16, activation='relu')(input_sent)

# Merge both
merged = Concatenate()([x1, x2])
x = Dense(32, activation='relu')(merged)
x = Dropout(0.2)(x)
output = Dense(1)(x)  # predicted price

model = Model(inputs=[input_stock, input_sent], outputs=output)
model.compile(optimizer='adam', loss='mse')

# === Train ===
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    [X1_train, X2_train], y_train,
    validation_data=([X1_test, X2_test], y_test),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# === Save model ===
model.save('models/hybrid_model.h5')
print("✅ Model saved to models/hybrid_model.h5")

from sklearn.metrics import mean_squared_error

# Predict on test data
y_pred = model.predict([X1_test, X2_test])

# Inverse scale both predicted and true values
y_pred_inv = scaler_y.inverse_transform(y_pred)
y_test_inv = scaler_y.inverse_transform(y_test)

# Compute RMSE
rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
print(f"✅ Test RMSE: {rmse:.4f}")

from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_test, y_pred)
print(f"MAE: {mae:.4f}")


from sklearn.metrics import r2_score
r2 = r2_score(y_test, y_pred)
print(f"R² Score: {r2:.4f}")
