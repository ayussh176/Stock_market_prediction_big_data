"""
══════════════════════════════════════════════════════════════
 LSTM Model — Stock Price Prediction
 Builds and trains a deep LSTM neural network to predict
 the next-day closing price using a 60-day sliding window
 of technical indicators from the Gold layer.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

# ══════════════════════ Configuration ══════════════════════

GOLD_LOCAL = os.getenv("GOLD_LAYER_HDFS", "./data/gold")
LSTM_MODEL_PATH = os.getenv("LSTM_MODEL_PATH", "./models/saved/lstm_stock.h5")
SCALER_PATH = os.getenv("SCALER_PATH", "./models/saved/scaler.pkl")

# Model hyperparameters
SEQUENCE_LENGTH = 60      # 60-day sliding window
EPOCHS = 50               # Training epochs
BATCH_SIZE = 32           # Mini-batch size
VALIDATION_SPLIT = 0.1    # 10% validation data
LEARNING_RATE = 0.001     # Adam optimizer learning rate

# Feature columns for the LSTM input
FEATURE_COLUMNS = [
    "open", "high", "low", "close", "volume",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_upper", "bb_middle", "bb_lower",
    "ema_50", "ema_200", "obv",
    "close_lag_1", "close_lag_5", "close_lag_10"
]

TARGET_COLUMN = "close"


def load_gold_data() -> pd.DataFrame:
    """
    Load feature-engineered data from the Gold layer.
    Tries Spark Parquet first, falls back to CSV generation.

    Returns:
        DataFrame with all features and target column.
    """
    try:
        # Try reading Parquet from local Gold layer
        gold_path = "./data/gold"
        if os.path.exists(gold_path):
            print(f"[→] Reading Gold layer from: {gold_path}")
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.master("local[*]").appName("DataLoad").getOrCreate()
            spark_df = spark.read.parquet(gold_path)
            df = spark_df.toPandas()
            spark.stop()
            print(f"[✓] Loaded {len(df)} records from Gold layer")
            return df
    except Exception as e:
        print(f"[⚠] Parquet read failed: {e}")

    # Fallback: generate synthetic data for demonstration
    print("[→] Generating synthetic Gold layer data for training...")
    return generate_synthetic_data()


def generate_synthetic_data(n_records: int = 5000) -> pd.DataFrame:
    """
    Generate synthetic stock data with technical indicators for
    demonstration purposes when real data is not available.
    """
    np.random.seed(42)

    dates = pd.date_range(start="2014-01-01", periods=n_records, freq="B")
    base_price = 2500.0
    noise = np.random.normal(0, 1, n_records)
    trend = np.linspace(0, 500, n_records)

    # Generate OHLCV
    close = base_price + trend + np.cumsum(noise * 10)
    close = np.maximum(close, 100)  # Ensure positive prices

    df = pd.DataFrame({
        "date": dates,
        "open": close * (1 + np.random.uniform(-0.02, 0.02, n_records)),
        "high": close * (1 + np.random.uniform(0.001, 0.03, n_records)),
        "low": close * (1 - np.random.uniform(0.001, 0.03, n_records)),
        "close": close,
        "volume": np.random.randint(1000000, 50000000, n_records),
        "symbol": "RELIANCE"
    })

    # Add technical indicators (simplified)
    df["rsi_14"] = 50 + np.random.normal(0, 15, n_records).clip(-30, 30)
    df["macd"] = np.random.normal(0, 5, n_records)
    df["macd_signal"] = df["macd"].rolling(9).mean().fillna(0)
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["bb_middle"] = df["close"].rolling(20).mean().fillna(df["close"])
    df["bb_upper"] = df["bb_middle"] + 2 * df["close"].rolling(20).std().fillna(10)
    df["bb_lower"] = df["bb_middle"] - 2 * df["close"].rolling(20).std().fillna(10)
    df["ema_50"] = df["close"].ewm(span=50).mean()
    df["ema_200"] = df["close"].ewm(span=200).mean()
    df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).cumsum().fillna(0)
    df["close_lag_1"] = df["close"].shift(1)
    df["close_lag_5"] = df["close"].shift(5)
    df["close_lag_10"] = df["close"].shift(10)

    df.dropna(inplace=True)
    print(f"[✓] Generated {len(df)} synthetic records")
    return df


def prepare_sequences(data: np.ndarray, seq_length: int = SEQUENCE_LENGTH):
    """
    Create sliding window sequences for LSTM input.

    Args:
        data:       Scaled feature array (n_samples, n_features)
        seq_length: Number of timesteps per sequence

    Returns:
        X: (n_sequences, seq_length, n_features)
        y: (n_sequences,) — next-day close price (scaled)
    """
    X, y = [], []
    close_idx = FEATURE_COLUMNS.index(TARGET_COLUMN)

    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length:i])
        y.append(data[i, close_idx])

    X = np.array(X)
    y = np.array(y)

    print(f"[✓] Created {len(X)} sequences of shape {X.shape}")
    return X, y


def build_lstm_model(input_shape: tuple):
    """
    Build the LSTM neural network architecture.

    Architecture:
      Input (60, n_features)
      → LSTM(128, return_sequences=True)
      → Dropout(0.2)
      → LSTM(64)
      → Dropout(0.2)
      → Dense(32, relu)
      → Dense(1) — predicted next-day close
    """
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.optimizers import Adam

    print(f"[→] Building LSTM model — input shape: {input_shape}")

    model = Sequential([
        Input(shape=input_shape),

        # First LSTM layer — 128 units, return sequences for stacking
        LSTM(128, return_sequences=True,
             kernel_initializer='glorot_uniform',
             recurrent_initializer='orthogonal'),
        Dropout(0.2),

        # Second LSTM layer — 64 units
        LSTM(64, return_sequences=False,
             kernel_initializer='glorot_uniform',
             recurrent_initializer='orthogonal'),
        Dropout(0.2),

        # Fully connected layers
        Dense(32, activation='relu'),
        Dense(1)  # Output: predicted close price
    ])

    # Compile with Adam optimizer and MSE loss
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

    model.summary()
    return model


def train_lstm():
    """
    End-to-end LSTM training pipeline:
      1. Load Gold layer data
      2. Scale features with MinMaxScaler
      3. Create 60-day sliding window sequences
      4. Build LSTM model
      5. Train with validation split
      6. Save model and scaler
    """
    import joblib
    from sklearn.preprocessing import MinMaxScaler
    import tensorflow as tf

    print("═" * 60)
    print("  LSTM Model Training — Stock Price Prediction")
    print(f"  Sequence Length : {SEQUENCE_LENGTH} days")
    print(f"  Epochs          : {EPOCHS}")
    print(f"  Batch Size      : {BATCH_SIZE}")
    print(f"  Features        : {len(FEATURE_COLUMNS)}")
    print("═" * 60)

    # ── Step 1: Load data ──
    df = load_gold_data()
    if df is None or df.empty:
        print("[✗] No data available for training.")
        return None, None

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # ── Step 2: Select features and scale ──
    feature_data = df[FEATURE_COLUMNS].values.astype(np.float64)

    # Handle any remaining NaN/inf values
    feature_data = np.nan_to_num(feature_data, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(feature_data)

    print(f"\n[✓] Data shape: {feature_data.shape}")
    print(f"    Feature range: [{feature_data.min():.2f}, {feature_data.max():.2f}]")
    print(f"    Scaled range : [{scaled_data.min():.2f}, {scaled_data.max():.2f}]")

    # ── Step 3: Create sequences ──
    X, y = prepare_sequences(scaled_data, SEQUENCE_LENGTH)

    # Time-based train/test split (80/20) — NO shuffling
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"\n[→] Train/Test split (time-based):")
    print(f"    Training   : {X_train.shape[0]} samples")
    print(f"    Testing    : {X_test.shape[0]} samples")

    # ── Step 4: Build model ──
    input_shape = (SEQUENCE_LENGTH, len(FEATURE_COLUMNS))
    model = build_lstm_model(input_shape)

    # ── Step 5: Train ──
    print(f"\n[→] Training LSTM for {EPOCHS} epochs...")

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
        )
    ]

    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1
    )

    # ── Step 6: Evaluate ──
    print("\n[→] Evaluating on test set...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"    Test Loss (MSE) : {test_loss:.6f}")
    print(f"    Test MAE        : {test_mae:.6f}")

    # Inverse transform predictions for real-world metrics
    y_pred_scaled = model.predict(X_test, verbose=0).flatten()

    # Create dummy arrays for inverse transform (only need close column)
    close_idx = FEATURE_COLUMNS.index("close")
    dummy = np.zeros((len(y_test), len(FEATURE_COLUMNS)))
    dummy[:, close_idx] = y_test
    y_test_actual = scaler.inverse_transform(dummy)[:, close_idx]

    dummy[:, close_idx] = y_pred_scaled
    y_pred_actual = scaler.inverse_transform(dummy)[:, close_idx]

    # Real-world metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    mae = mean_absolute_error(y_test_actual, y_pred_actual)
    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

    print(f"\n    Real-world MAE  : ₹{mae:.2f}")
    print(f"    Real-world RMSE : ₹{rmse:.2f}")

    # Final training loss
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    print(f"\n    Final Train Loss: {final_train_loss:.6f}")
    print(f"    Final Val Loss  : {final_val_loss:.6f}")

    # ── Step 7: Save model and scaler ──
    os.makedirs(os.path.dirname(LSTM_MODEL_PATH), exist_ok=True)
    model.save(LSTM_MODEL_PATH)
    print(f"\n[✓] LSTM model saved to: {LSTM_MODEL_PATH}")

    joblib.dump(scaler, SCALER_PATH)
    print(f"[✓] Scaler saved to: {SCALER_PATH}")

    return model, history


if __name__ == "__main__":
    model, history = train_lstm()
    if model:
        print("\n[✓] LSTM training complete!")
