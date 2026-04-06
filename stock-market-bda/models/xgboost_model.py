"""
══════════════════════════════════════════════════════════════
 XGBoost Model — Buy/Hold/Sell Signal Classifier
 Trains an XGBClassifier on Gold layer features to predict
 trading signals. Uses time-based train/test split, prints
 classification report, confusion matrix, and top-10 features.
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

XGBOOST_MODEL_PATH = os.getenv("XGBOOST_MODEL_PATH", "./models/saved/xgboost_signal.pkl")

# Signal thresholds
BUY_THRESHOLD = 0.01    # +1% → BUY
SELL_THRESHOLD = -0.01  # -1% → SELL

# XGBoost hyperparameters
N_ESTIMATORS = 300
MAX_DEPTH = 6
LEARNING_RATE = 0.05
EVAL_METRIC = "mlogloss"

# Feature columns (exclude close since we derive target from it)
FEATURE_COLUMNS = [
    "open", "high", "low", "volume",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_upper", "bb_middle", "bb_lower",
    "ema_50", "ema_200", "obv",
    "close_lag_1", "close_lag_5", "close_lag_10"
]


def load_gold_data() -> pd.DataFrame:
    """Load feature-engineered data from the Gold layer."""
    try:
        gold_path = "./data/gold"
        if os.path.exists(gold_path):
            print(f"[→] Reading Gold layer from: {gold_path}")
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.master("local[*]").appName("XGBLoad").getOrCreate()
            df = spark.read.parquet(gold_path).toPandas()
            spark.stop()
            print(f"[✓] Loaded {len(df)} records")
            return df
    except Exception as e:
        print(f"[⚠] Parquet read failed: {e}")

    # Fallback: generate synthetic data
    print("[→] Generating synthetic data for training...")
    return generate_synthetic_data()


def generate_synthetic_data(n_records: int = 5000) -> pd.DataFrame:
    """Generate synthetic stock data for demonstration."""
    np.random.seed(42)

    dates = pd.date_range(start="2014-01-01", periods=n_records, freq="B")
    base = 2500.0
    close = base + np.linspace(0, 500, n_records) + np.cumsum(np.random.normal(0, 10, n_records))
    close = np.maximum(close, 100)

    df = pd.DataFrame({
        "date": dates,
        "open": close * (1 + np.random.uniform(-0.02, 0.02, n_records)),
        "high": close * (1 + np.random.uniform(0.001, 0.03, n_records)),
        "low": close * (1 - np.random.uniform(0.001, 0.03, n_records)),
        "close": close,
        "volume": np.random.randint(1_000_000, 50_000_000, n_records),
        "rsi_14": 50 + np.random.normal(0, 15, n_records).clip(-30, 30),
        "macd": np.random.normal(0, 5, n_records),
        "macd_signal": np.random.normal(0, 3, n_records),
        "macd_hist": np.random.normal(0, 2, n_records),
        "bb_upper": close + np.random.uniform(10, 50, n_records),
        "bb_middle": close,
        "bb_lower": close - np.random.uniform(10, 50, n_records),
        "ema_50": close + np.random.normal(0, 5, n_records),
        "ema_200": close + np.random.normal(0, 10, n_records),
        "obv": np.cumsum(np.random.choice([-1, 1], n_records) * np.random.randint(100000, 1000000, n_records)),
        "close_lag_1": np.roll(close, 1),
        "close_lag_5": np.roll(close, 5),
        "close_lag_10": np.roll(close, 10),
        "symbol": "RELIANCE"
    })

    df.iloc[:10, -4:] = np.nan
    df.dropna(inplace=True)
    return df


def create_signal_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the trading signal target variable.

    BUY  : if next_close > close * 1.01  (+1%)
    SELL : if next_close < close * 0.99  (-1%)
    HOLD : otherwise
    """
    df = df.copy()
    df["next_close"] = df["close"].shift(-1)
    df["pct_change"] = (df["next_close"] - df["close"]) / df["close"]

    # Create signal labels
    conditions = [
        df["pct_change"] > BUY_THRESHOLD,
        df["pct_change"] < SELL_THRESHOLD,
    ]
    choices = ["BUY", "SELL"]
    df["signal"] = np.select(conditions, choices, default="HOLD")

    # Drop the last row (no next_close available)
    df.dropna(subset=["next_close"], inplace=True)

    # Print signal distribution
    signal_dist = df["signal"].value_counts()
    print(f"\n[→] Signal distribution:")
    for sig, count in signal_dist.items():
        print(f"    {sig:5s}: {count:6,} ({count / len(df) * 100:.1f}%)")

    return df


def train_xgboost():
    """
    End-to-end XGBoost training pipeline:
      1. Load Gold layer data
      2. Create BUY/HOLD/SELL signal target
      3. Time-based 80/20 split (no shuffling)
      4. Train XGBClassifier
      5. Evaluate and print metrics
      6. Print top-10 feature importances
      7. Save model
    """
    from xgboost import XGBClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import (
        classification_report, confusion_matrix, accuracy_score, f1_score
    )

    print("═" * 60)
    print("  XGBoost Training — Buy/Hold/Sell Classifier")
    print(f"  Estimators      : {N_ESTIMATORS}")
    print(f"  Max Depth       : {MAX_DEPTH}")
    print(f"  Learning Rate   : {LEARNING_RATE}")
    print(f"  BUY Threshold   : +{BUY_THRESHOLD * 100}%")
    print(f"  SELL Threshold  : {SELL_THRESHOLD * 100}%")
    print("═" * 60)

    # ── Step 1: Load data ──
    df = load_gold_data()
    if df is None or df.empty:
        print("[✗] No data available for training.")
        return None

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # ── Step 2: Create signal target ──
    df = create_signal_target(df)

    # ── Step 3: Prepare features and labels ──
    X = df[FEATURE_COLUMNS].values.astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df["signal"])
    print(f"\n[→] Classes: {list(le.classes_)}")

    # Time-based split (80/20 — no shuffling!)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"\n[→] Train/Test split (time-based, no shuffle):")
    print(f"    Training : {len(X_train):,} samples")
    print(f"    Testing  : {len(X_test):,} samples")

    # ── Step 4: Train XGBoost ──
    print(f"\n[→] Training XGBoost classifier...")

    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        use_label_encoder=False,
        eval_metric=EVAL_METRIC,
        objective="multi:softprob",
        num_class=len(le.classes_),
        random_state=42,
        n_jobs=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
    )

    # Train with eval set for monitoring
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )

    # ── Step 5: Evaluate ──
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"\n{'═' * 60}")
    print(f"  XGBoost Results")
    print(f"{'═' * 60}")
    print(f"  Accuracy : {accuracy:.4f} ({accuracy * 100:.1f}%)")
    print(f"  F1 Score : {f1:.4f}")

    # Classification report
    print(f"\n[→] Classification Report:")
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    print(report)

    # Confusion matrix
    print(f"[→] Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    print(cm_df.to_string())

    # ── Step 6: Feature importances (Top 10) ──
    print(f"\n[→] Top-10 Feature Importances:")
    importances = model.feature_importances_
    feat_imp = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": importances
    }).sort_values("importance", ascending=False)

    for i, row in feat_imp.head(10).iterrows():
        bar = "█" * int(row["importance"] * 50)
        print(f"    {row['feature']:18s} {row['importance']:.4f} {bar}")

    # ── Step 7: Save model and label encoder ──
    os.makedirs(os.path.dirname(XGBOOST_MODEL_PATH), exist_ok=True)

    save_data = {
        "model": model,
        "label_encoder": le,
        "feature_columns": FEATURE_COLUMNS,
        "accuracy": accuracy,
        "f1_score": f1,
        "trained_at": datetime.now().isoformat()
    }
    joblib.dump(save_data, XGBOOST_MODEL_PATH)
    print(f"\n[✓] XGBoost model saved to: {XGBOOST_MODEL_PATH}")

    return model, le


if __name__ == "__main__":
    model, le = train_xgboost()
    if model:
        print("\n[✓] XGBoost training complete!")
