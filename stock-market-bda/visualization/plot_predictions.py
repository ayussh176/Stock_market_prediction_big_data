"""
══════════════════════════════════════════════════════════════
 Plot Predictions — Matplotlib Visualization
 Loads actual vs predicted prices from Cassandra (or local
 data) and creates publication-quality charts with BUY/SELL
 signal markers from XGBoost.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

# Use non-interactive backend for server environments
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch

# Output directory
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def fetch_prediction_data(symbol: str) -> pd.DataFrame:
    """
    Fetch actual vs predicted prices from Cassandra.
    Falls back to synthetic data if Cassandra is unavailable.
    """
    try:
        from prediction.write_to_cassandra import read_predictions
        results = read_predictions(symbol, limit=100)

        if results:
            df = pd.DataFrame(results)
            df["prediction_time"] = pd.to_datetime(df["prediction_time"])
            df = df.sort_values("prediction_time")
            print(f"[✓] Loaded {len(df)} predictions from Cassandra for {symbol}")
            return df
    except Exception as e:
        print(f"[⚠] Cassandra fetch failed: {e}")

    # Fallback: generate synthetic prediction data for visualization
    print("[→] Generating synthetic prediction data...")
    return generate_synthetic_predictions(symbol)


def generate_synthetic_predictions(symbol: str, n_days: int = 90) -> pd.DataFrame:
    """Generate synthetic actual vs predicted data for demonstration."""
    np.random.seed(42)

    dates = pd.date_range(end=datetime.now(), periods=n_days, freq="B")
    base = 2500.0
    trend = np.linspace(0, 200, n_days)
    noise = np.cumsum(np.random.normal(0, 15, n_days))

    actual = base + trend + noise
    predicted = actual + np.random.normal(0, 20, n_days)

    # Generate realistic signals
    pct_change = np.diff(actual) / actual[:-1]
    signals = ["HOLD"] * n_days
    for i in range(1, n_days):
        if pct_change[i - 1] > 0.01:
            signals[i] = "BUY"
        elif pct_change[i - 1] < -0.01:
            signals[i] = "SELL"

    return pd.DataFrame({
        "prediction_time": dates,
        "actual_price": np.round(actual, 2),
        "predicted_price": np.round(predicted, 2),
        "signal": signals,
        "confidence": np.random.uniform(0.6, 0.95, n_days).round(4),
        "symbol": symbol
    })


def plot_predictions(symbol: str = "RELIANCE", save: bool = True):
    """
    Create a comprehensive prediction visualization:
      1. Actual vs Predicted price lines
      2. BUY/SELL signal markers from XGBoost
      3. Prediction error band
      4. Volume overlay (if available)

    Args:
        symbol: Stock ticker symbol.
        save:   Whether to save as PNG.
    """
    # Fetch data
    df = fetch_prediction_data(symbol)
    if df is None or df.empty:
        print(f"[✗] No data to plot for {symbol}")
        return

    # Setup figure with dark theme
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), gridspec_kw={"height_ratios": [4, 1, 1]})
    fig.patch.set_facecolor("#1a1a2e")

    for ax in axes:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")

    dates = df["prediction_time"]
    actual = df["actual_price"]
    predicted = df["predicted_price"]

    # ── Plot 1: Actual vs Predicted ──
    ax1 = axes[0]

    # Actual price line (blue)
    ax1.plot(dates, actual, color="#00d2ff", linewidth=2.0,
             label="Actual Price", alpha=0.9)

    # Predicted price line (red dashed)
    ax1.plot(dates, predicted, color="#ff6b6b", linewidth=1.8,
             linestyle="--", label="LSTM Prediction", alpha=0.8)

    # Fill between for prediction error band
    ax1.fill_between(dates, actual, predicted, alpha=0.15, color="#ff6b6b")

    # BUY signals (green triangles)
    buy_mask = df["signal"] == "BUY"
    if buy_mask.any():
        ax1.scatter(dates[buy_mask], actual[buy_mask],
                    marker="^", color="#00ff88", s=100, zorder=5,
                    label="BUY Signal", edgecolors="white", linewidths=0.5)

    # SELL signals (red inverted triangles)
    sell_mask = df["signal"] == "SELL"
    if sell_mask.any():
        ax1.scatter(dates[sell_mask], actual[sell_mask],
                    marker="v", color="#ff4444", s=100, zorder=5,
                    label="SELL Signal", edgecolors="white", linewidths=0.5)

    ax1.set_title(f"{symbol} — Actual vs Predicted Stock Prices",
                  fontsize=16, fontweight="bold", color="white", pad=15)
    ax1.set_ylabel("Price (₹)", fontsize=12, color="white")
    ax1.legend(loc="upper left", fontsize=10, facecolor="#16213e",
               edgecolor="white", labelcolor="white")
    ax1.grid(True, alpha=0.2)

    # ── Plot 2: Prediction Error ──
    ax2 = axes[1]
    error = predicted - actual
    error_colors = ["#00ff88" if e >= 0 else "#ff4444" for e in error]
    ax2.bar(dates, error, color=error_colors, alpha=0.7, width=1)
    ax2.axhline(y=0, color="white", linewidth=0.5, alpha=0.5)
    ax2.set_title("Prediction Error (Predicted - Actual)",
                  fontsize=12, color="white", pad=5)
    ax2.set_ylabel("Error (₹)", fontsize=10, color="white")
    ax2.grid(True, alpha=0.2)

    # ── Plot 3: Confidence Score ──
    ax3 = axes[2]
    confidence = df["confidence"]
    ax3.fill_between(dates, confidence, alpha=0.4, color="#ffd700")
    ax3.plot(dates, confidence, color="#ffd700", linewidth=1.5)
    ax3.set_title("XGBoost Signal Confidence",
                  fontsize=12, color="white", pad=5)
    ax3.set_ylabel("Confidence", fontsize=10, color="white")
    ax3.set_ylim(0, 1)
    ax3.grid(True, alpha=0.2)

    # Format x-axis dates
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", color="white")

    # Add summary stats
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    fig.text(0.99, 0.99,
             f"MAE: ₹{mae:.2f}  |  RMSE: ₹{rmse:.2f}  |  "
             f"BUY: {buy_mask.sum()}  |  SELL: {sell_mask.sum()}",
             fontsize=10, ha="right", va="top", color="#aaaaaa",
             transform=fig.transFigure)

    plt.tight_layout()

    # Save
    if save:
        filename = f"{OUTPUT_DIR}/prediction_{symbol.replace('.', '_')}.png"
        plt.savefig(filename, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"[✓] Chart saved to: {filename}")

    plt.close()
    return fig


if __name__ == "__main__":
    symbols = ["RELIANCE", "TCS", "INFY"]
    for sym in symbols:
        print(f"\n[→] Plotting predictions for {sym}...")
        plot_predictions(sym)

    print(f"\n[✓] All charts saved to: {OUTPUT_DIR}/")
