"""
══════════════════════════════════════════════════════════════
 Prediction Engine — Stock Price & Signal Forecaster
 Loads trained LSTM (.h5) and XGBoost (.pkl) models, fetches
 last 60 days of data, and generates price prediction +
 trading signal (BUY/HOLD/SELL) with confidence score.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

import joblib
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

# ══════════════════════ Configuration ══════════════════════

LSTM_MODEL_PATH = os.getenv("LSTM_MODEL_PATH", "./models/saved/lstm_stock.h5")
XGBOOST_MODEL_PATH = os.getenv("XGBOOST_MODEL_PATH", "./models/saved/xgboost_signal.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "./models/saved/scaler.pkl")

SEQUENCE_LENGTH = 60

# Feature columns (must match training)
LSTM_FEATURES = [
    "open", "high", "low", "close", "volume",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_upper", "bb_middle", "bb_lower",
    "ema_50", "ema_200", "obv",
    "close_lag_1", "close_lag_5", "close_lag_10"
]

XGB_FEATURES = [
    "open", "high", "low", "volume",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_upper", "bb_middle", "bb_lower",
    "ema_50", "ema_200", "obv",
    "close_lag_1", "close_lag_5", "close_lag_10"
]

# Cached models
_lstm_model = None
_xgb_data = None
_scaler = None


def load_models():
    """
    Load all trained models into memory.
    Caches them for subsequent predictions.
    """
    global _lstm_model, _xgb_data, _scaler

    # Load LSTM
    if _lstm_model is None:
        try:
            import tensorflow as tf
            _lstm_model = tf.keras.models.load_model(LSTM_MODEL_PATH)
            print(f"[✓] LSTM model loaded from: {LSTM_MODEL_PATH}")
        except Exception as e:
            print(f"[⚠] LSTM model not found: {e}")
            _lstm_model = None

    # Load XGBoost
    if _xgb_data is None:
        try:
            _xgb_data = joblib.load(XGBOOST_MODEL_PATH)
            print(f"[✓] XGBoost model loaded from: {XGBOOST_MODEL_PATH}")
        except Exception as e:
            print(f"[⚠] XGBoost model not found: {e}")
            _xgb_data = None

    # Load scaler
    if _scaler is None:
        try:
            _scaler = joblib.load(SCALER_PATH)
            print(f"[✓] Scaler loaded from: {SCALER_PATH}")
        except Exception as e:
            print(f"[⚠] Scaler not found: {e}")
            _scaler = None


def fetch_recent_data(symbol: str) -> pd.DataFrame:
    """
    Fetch the last 60+ days of stock data for a given symbol.
    Tries Gold layer first, falls back to yfinance for live data.
    """
    try:
        # Try Gold layer (local Parquet)
        gold_path = "./data/gold"
        if os.path.exists(gold_path):
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.master("local[*]").appName("PredFetch").getOrCreate()
            df = spark.read.parquet(gold_path)

            clean_symbol = symbol.replace(".NS", "").replace(".BO", "")
            pdf = df.filter(df.symbol == clean_symbol).toPandas()
            spark.stop()

            if not pdf.empty:
                pdf = pdf.sort_values("date").tail(SEQUENCE_LENGTH + 10)
                print(f"[✓] Fetched {len(pdf)} records from Gold layer for {symbol}")
                return pdf
    except Exception as e:
        print(f"[⚠] Gold layer fetch failed: {e}")

    # Fallback: use yfinance for recent data
    try:
        import yfinance as yf
        print(f"[→] Fetching live data from yfinance for {symbol}...")
        ticker = yf.Ticker(symbol)
        df = ticker.history(period="120d", interval="1d")

        if df.empty:
            print(f"[✗] No data available for {symbol}")
            return None

        df.reset_index(inplace=True)
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]

        # Add simplified technical indicators
        df = add_simple_features(df)
        print(f"[✓] Fetched {len(df)} records from yfinance")
        return df

    except Exception as e:
        print(f"[✗] yfinance fetch failed: {e}")
        return None


def add_simple_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add basic technical indicators for prediction when Gold layer is unavailable."""
    df = df.copy()

    # RSI
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df["close"].ewm(span=12).mean()
    ema26 = df["close"].ewm(span=26).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Bollinger Bands
    df["bb_middle"] = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    df["bb_upper"] = df["bb_middle"] + 2 * bb_std
    df["bb_lower"] = df["bb_middle"] - 2 * bb_std

    # EMAs
    df["ema_50"] = df["close"].ewm(span=50).mean()
    df["ema_200"] = df["close"].ewm(span=200).mean()

    # OBV
    df["obv"] = (np.sign(df["close"].diff()) * df["volume"]).cumsum()

    # Lag features
    df["close_lag_1"] = df["close"].shift(1)
    df["close_lag_5"] = df["close"].shift(5)
    df["close_lag_10"] = df["close"].shift(10)

    df.dropna(inplace=True)
    return df


def predict(symbol: str) -> dict:
    """
    Generate a stock prediction for the given symbol.

    Returns:
        dict with: symbol, predicted_price, signal, confidence, timestamp,
                   actual_price, model_used
    """
    load_models()

    result = {
        "symbol": symbol,
        "predicted_price": None,
        "actual_price": None,
        "signal": "HOLD",
        "confidence": 0.0,
        "timestamp": datetime.now().isoformat(),
        "model_used": "LSTM + XGBoost"
    }

    # Fetch recent data
    df = fetch_recent_data(symbol)
    if df is None or len(df) < SEQUENCE_LENGTH:
        print(f"[✗] Insufficient data for prediction (need {SEQUENCE_LENGTH} days)")
        # Return a basic prediction using last known price
        result["signal"] = "HOLD"
        result["confidence"] = 0.0
        return result

    # Current actual price
    result["actual_price"] = round(float(df["close"].iloc[-1]), 2)

    # ── LSTM Prediction: Next-day price ──
    if _lstm_model is not None and _scaler is not None:
        try:
            # Prepare features
            features = df[LSTM_FEATURES].fillna(0).values[-SEQUENCE_LENGTH:]
            features = np.nan_to_num(features, nan=0.0)

            # Scale
            scaled = _scaler.transform(features)

            # Reshape for LSTM: (1, seq_length, n_features)
            X = scaled.reshape(1, SEQUENCE_LENGTH, len(LSTM_FEATURES))

            # Predict
            pred_scaled = _lstm_model.predict(X, verbose=0)[0][0]

            # Inverse transform to get actual price
            close_idx = LSTM_FEATURES.index("close")
            dummy = np.zeros((1, len(LSTM_FEATURES)))
            dummy[0, close_idx] = pred_scaled
            pred_price = _scaler.inverse_transform(dummy)[0, close_idx]

            result["predicted_price"] = round(float(pred_price), 2)
            print(f"[✓] LSTM predicted price: ₹{result['predicted_price']}")

        except Exception as e:
            print(f"[⚠] LSTM prediction failed: {e}")

    # ── XGBoost Prediction: Trading signal ──
    if _xgb_data is not None:
        try:
            xgb_model = _xgb_data["model"]
            le = _xgb_data["label_encoder"]

            # Latest feature vector
            latest = df[XGB_FEATURES].fillna(0).values[-1:]
            latest = np.nan_to_num(latest, nan=0.0)

            # Predict signal
            signal_idx = xgb_model.predict(latest)[0]
            signal = le.inverse_transform([signal_idx])[0]

            # Confidence from probability
            probs = xgb_model.predict_proba(latest)[0]
            confidence = round(float(max(probs)), 4)

            result["signal"] = signal
            result["confidence"] = confidence
            print(f"[✓] XGBoost signal: {signal} (confidence: {confidence})")

        except Exception as e:
            print(f"[⚠] XGBoost prediction failed: {e}")

    # ── Fallback: compute signal from LSTM price ──
    if result["predicted_price"] and result["actual_price"]:
        pct_change = (result["predicted_price"] - result["actual_price"]) / result["actual_price"]

        if result["signal"] == "HOLD" and abs(pct_change) > 0.01:
            result["signal"] = "BUY" if pct_change > 0.01 else "SELL"
            result["confidence"] = round(min(abs(pct_change) * 10, 0.99), 4)

    print(f"\n[✓] Final prediction for {symbol}:")
    print(f"    Current Price  : ₹{result['actual_price']}")
    print(f"    Predicted Price: ₹{result['predicted_price']}")
    print(f"    Signal         : {result['signal']}")
    print(f"    Confidence     : {result['confidence']}")

    return result


if __name__ == "__main__":
    # Test predictions for multiple symbols
    symbols = ["RELIANCE.NS", "TCS.NS", "INFY.NS"]
    for sym in symbols:
        print(f"\n{'═' * 50}")
        result = predict(sym)
        print(f"{'═' * 50}")
