"""
══════════════════════════════════════════════════════════════
 Feature Engineering — Silver → Gold Layer Transformation
 Reads cleaned OHLCV from the Silver layer and computes
 per-symbol technical indicators using PySpark Window
 functions: RSI, MACD, Bollinger Bands, EMA, OBV, Lag features.
══════════════════════════════════════════════════════════════
"""

import os
import sys
from dotenv import load_dotenv
from pyspark.sql import functions as F
from pyspark.sql.window import Window

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

from config.spark_config import get_spark_session

# ══════════════════════ Configuration ══════════════════════

SILVER_LAYER = os.getenv("SILVER_LAYER_HDFS", "/user/stock/silver")
GOLD_LAYER = os.getenv("GOLD_LAYER_HDFS", "/user/stock/gold")
SILVER_LOCAL = "./data/silver"
GOLD_LOCAL = "./data/gold"


def read_silver_data(spark):
    """
    Read cleaned OHLCV data from the Silver layer (Parquet).
    Tries HDFS first, falls back to local filesystem.
    """
    try:
        print(f"[→] Reading Silver layer from HDFS: {SILVER_LAYER}")
        df = spark.read.parquet(f"hdfs://hadoop-namenode:9000{SILVER_LAYER}")
        print(f"[✓] Read {df.count()} records from HDFS Silver layer")
        return df
    except Exception as e:
        print(f"[⚠] HDFS read failed: {e}")
        print(f"[→] Falling back to local: {SILVER_LOCAL}")
        try:
            df = spark.read.parquet(SILVER_LOCAL)
            print(f"[✓] Read {df.count()} records from local Silver layer")
            return df
        except Exception as e2:
            print(f"[✗] Local read also failed: {e2}")
            return None


def compute_rsi(df, period: int = 14):
    """
    Compute Relative Strength Index (RSI) over a given period.

    RSI = 100 - (100 / (1 + RS))
    RS  = avg_gain / avg_loss over `period` days
    """
    print(f"[→] Computing RSI ({period}-day)...")

    window = Window.partitionBy("symbol").orderBy("date")
    avg_window = (
        Window.partitionBy("symbol")
        .orderBy("date")
        .rowsBetween(-(period - 1), 0)
    )

    # Daily price changes
    df = df.withColumn("price_change", F.col("close") - F.lag("close").over(window))

    # Separate gains and losses
    df = df.withColumn("gain", F.when(F.col("price_change") > 0, F.col("price_change")).otherwise(0.0))
    df = df.withColumn("loss", F.when(F.col("price_change") < 0, F.abs(F.col("price_change"))).otherwise(0.0))

    # Moving averages of gains and losses
    df = df.withColumn("avg_gain", F.avg("gain").over(avg_window))
    df = df.withColumn("avg_loss", F.avg("loss").over(avg_window))

    # RSI calculation
    df = df.withColumn(
        "rsi_14",
        F.when(
            F.col("avg_loss") == 0, 100.0
        ).otherwise(
            F.round(100.0 - (100.0 / (1.0 + F.col("avg_gain") / F.col("avg_loss"))), 2)
        )
    )

    # Drop intermediate columns
    df = df.drop("price_change", "gain", "loss", "avg_gain", "avg_loss")
    return df


def compute_macd(df, fast: int = 12, slow: int = 26, signal: int = 9):
    """
    Compute Moving Average Convergence Divergence (MACD).

    MACD Line = EMA(fast) - EMA(slow)
    Signal Line = EMA of MACD Line
    Histogram = MACD Line - Signal Line
    """
    print(f"[→] Computing MACD ({fast}, {slow}, {signal})...")

    # EMA approximation using simple moving averages with window functions
    fast_window = (
        Window.partitionBy("symbol").orderBy("date")
        .rowsBetween(-(fast - 1), 0)
    )
    slow_window = (
        Window.partitionBy("symbol").orderBy("date")
        .rowsBetween(-(slow - 1), 0)
    )
    signal_window = (
        Window.partitionBy("symbol").orderBy("date")
        .rowsBetween(-(signal - 1), 0)
    )

    # Fast and slow EMAs (approximated with SMA for distributed computation)
    df = df.withColumn("ema_fast", F.round(F.avg("close").over(fast_window), 2))
    df = df.withColumn("ema_slow", F.round(F.avg("close").over(slow_window), 2))

    # MACD line
    df = df.withColumn("macd", F.round(F.col("ema_fast") - F.col("ema_slow"), 2))

    # Signal line (EMA of MACD)
    df = df.withColumn("macd_signal", F.round(F.avg("macd").over(signal_window), 2))

    # Histogram
    df = df.withColumn("macd_hist", F.round(F.col("macd") - F.col("macd_signal"), 2))

    # Clean up
    df = df.drop("ema_fast", "ema_slow")
    return df


def compute_bollinger_bands(df, period: int = 20, num_std: float = 2.0):
    """
    Compute Bollinger Bands (upper, middle, lower).

    Middle = SMA(period)
    Upper = Middle + num_std * StdDev
    Lower = Middle - num_std * StdDev
    """
    print(f"[→] Computing Bollinger Bands ({period}-day, {num_std} std)...")

    bb_window = (
        Window.partitionBy("symbol").orderBy("date")
        .rowsBetween(-(period - 1), 0)
    )

    df = df.withColumn("bb_middle", F.round(F.avg("close").over(bb_window), 2))
    df = df.withColumn("bb_std", F.stddev("close").over(bb_window))
    df = df.withColumn("bb_upper", F.round(F.col("bb_middle") + num_std * F.col("bb_std"), 2))
    df = df.withColumn("bb_lower", F.round(F.col("bb_middle") - num_std * F.col("bb_std"), 2))
    df = df.drop("bb_std")

    return df


def compute_ema(df, periods: list = [50, 200]):
    """
    Compute Exponential Moving Average (approximated with SMA)
    for specified periods (default: 50-day and 200-day).
    """
    for period in periods:
        print(f"[→] Computing EMA ({period}-day)...")
        ema_window = (
            Window.partitionBy("symbol").orderBy("date")
            .rowsBetween(-(period - 1), 0)
        )
        col_name = f"ema_{period}"
        df = df.withColumn(col_name, F.round(F.avg("close").over(ema_window), 2))

    return df


def compute_obv(df):
    """
    Compute On-Balance Volume (OBV).

    OBV increases when close > prev_close, decreases when close < prev_close.
    """
    print("[→] Computing OBV (On-Balance Volume)...")

    window = Window.partitionBy("symbol").orderBy("date")
    cumsum_window = Window.partitionBy("symbol").orderBy("date").rowsBetween(
        Window.unboundedPreceding, 0
    )

    df = df.withColumn("prev_close_obv", F.lag("close").over(window))
    df = df.withColumn(
        "obv_change",
        F.when(F.col("close") > F.col("prev_close_obv"), F.col("volume"))
        .when(F.col("close") < F.col("prev_close_obv"), -F.col("volume"))
        .otherwise(0)
    )
    df = df.withColumn("obv", F.sum("obv_change").over(cumsum_window))
    df = df.drop("prev_close_obv", "obv_change")

    return df


def compute_lag_features(df, lags: list = [1, 5, 10]):
    """
    Create lag features for the close price.

    Adds: close_lag_1, close_lag_5, close_lag_10
    """
    print(f"[→] Computing lag features: {lags}")

    window = Window.partitionBy("symbol").orderBy("date")

    for lag in lags:
        col_name = f"close_lag_{lag}"
        df = df.withColumn(col_name, F.round(F.lag("close", lag).over(window), 2))

    return df


def run_feature_engineering():
    """
    Main pipeline: read Silver layer, compute all technical
    indicators, and write the Gold layer.
    """
    spark = None
    try:
        spark = get_spark_session("FeatureEngineering")

        # Read Silver layer data
        df = read_silver_data(spark)
        if df is None:
            return

        print(f"\n[→] Initial schema:")
        df.printSchema()
        print(f"    Rows: {df.count():,}")


        # ══════════════════════ Feature Engineering Pipeline ══════════════════════

        # 1. RSI (14-day)
        df = compute_rsi(df, period=14)

        # 2. MACD (12, 26, 9)
        df = compute_macd(df, fast=12, slow=26, signal=9)

        # 3. Bollinger Bands (20-day, 2 std)
        df = compute_bollinger_bands(df, period=20, num_std=2.0)

        # 4. EMA (50-day and 200-day)
        df = compute_ema(df, periods=[50, 200])

        # 5. OBV (On-Balance Volume)
        df = compute_obv(df)

        # 6. Lag features (1, 5, 10 days)
        df = compute_lag_features(df, lags=[1, 5, 10])


        # ══════════════════════ Output ══════════════════════

        # Drop rows with null features (initial rows won't have lags/MAs)
        df = df.dropna(subset=["rsi_14", "macd", "bb_upper", "ema_50", "close_lag_10"])

        # Select final columns in proper order
        final_columns = [
            "date", "open", "high", "low", "close", "volume",
            "rsi_14", "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_middle", "bb_lower",
            "ema_50", "ema_200", "obv",
            "close_lag_1", "close_lag_5", "close_lag_10",
            "symbol"
        ]
        df = df.select(*final_columns)

        print(f"\n[→] Gold layer schema:")
        df.printSchema()
        print(f"    Final rows: {df.count():,}")

        # Show sample
        print("\n[→] Sample feature-engineered data:")
        df.show(5, truncate=False)

        # ── Write Gold Layer ──
        try:
            output_path = f"hdfs://hadoop-namenode:9000{GOLD_LAYER}"
            print(f"\n[→] Writing Gold layer to HDFS: {GOLD_LAYER}")
            df.write.mode("overwrite").partitionBy("symbol").parquet(output_path)
            print(f"[✓] Gold layer written to HDFS")
        except Exception:
            print(f"[→] Falling back to local: {GOLD_LOCAL}")
            os.makedirs(GOLD_LOCAL, exist_ok=True)
            df.write.mode("overwrite").partitionBy("symbol").parquet(GOLD_LOCAL)
            print(f"[✓] Gold layer written locally to {GOLD_LOCAL}")

        # ── Print feature statistics ──
        print("\n[→] Feature statistics:")
        df.describe("rsi_14", "macd", "bb_upper", "ema_50", "obv").show()

    except Exception as e:
        print(f"[✗] Feature engineering pipeline failed: {e}")
        raise
    finally:
        if spark:
            spark.stop()
            print("[✓] SparkSession stopped.")


if __name__ == "__main__":
    run_feature_engineering()
