"""
══════════════════════════════════════════════════════════════
 Spark Cleaning — Bronze → Silver Layer Transformation
 Reads raw OHLCV CSV data from HDFS Bronze layer, performs
 cleaning (nulls, duplicates, outliers, types), and writes
 cleaned data to HDFS Silver layer as Parquet.
══════════════════════════════════════════════════════════════
"""

import os
import sys
from dotenv import load_dotenv
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, LongType
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

from config.spark_config import get_spark_session

# ══════════════════════ Configuration ══════════════════════

BRONZE_LAYER = os.getenv("BRONZE_LAYER_HDFS", "/user/stock/bronze")
SILVER_LAYER = os.getenv("SILVER_LAYER_HDFS", "/user/stock/silver")
BRONZE_LOCAL = os.getenv("BRONZE_LAYER_LOCAL", "./data/bronze")

# Maximum allowed daily price change (percentage) for outlier detection
MAX_DAILY_CHANGE_PCT = 20.0


def define_schema() -> StructType:
    """Define the schema for raw OHLCV CSV data."""
    return StructType([
        StructField("Date", StringType(), True),
        StructField("Open", DoubleType(), True),
        StructField("High", DoubleType(), True),
        StructField("Low", DoubleType(), True),
        StructField("Close", DoubleType(), True),
        StructField("Volume", LongType(), True),
    ])


def read_bronze_data(spark):
    """
    Read raw OHLCV data from the Bronze layer.
    Tries HDFS first, falls back to local filesystem.
    """
    schema = define_schema()

    try:
        # Try reading from HDFS
        print(f"[→] Reading Bronze layer from HDFS: {BRONZE_LAYER}")
        df = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "false")
            .schema(schema)
            .csv(f"hdfs://hadoop-namenode:9000{BRONZE_LAYER}/*/*/data.csv")
        )

        # Extract symbol and year from file path
        df = df.withColumn(
            "symbol",
            F.regexp_extract(F.input_file_name(), r"symbol=(\w+)", 1)
        )
        print(f"[✓] Read {df.count()} records from HDFS Bronze layer")
        return df

    except Exception as e:
        print(f"[⚠] HDFS read failed: {e}")
        print(f"[→] Falling back to local filesystem: {BRONZE_LOCAL}")

        # Fallback to local files
        try:
            import glob
            csv_files = glob.glob(
                os.path.join(BRONZE_LOCAL, "**", "data.csv"),
                recursive=True
            )

            if not csv_files:
                print("[✗] No CSV files found. Run fetch_historical.py first.")
                return None

            df = (
                spark.read
                .option("header", "true")
                .option("inferSchema", "false")
                .schema(schema)
                .csv(csv_files)
            )

            # Extract symbol from file path (local)
            df = df.withColumn(
                "symbol",
                F.regexp_extract(F.input_file_name(), r"symbol=(\w+)", 1)
            )
            print(f"[✓] Read {df.count()} records from local Bronze layer")
            return df

        except Exception as e2:
            print(f"[✗] Local read also failed: {e2}")
            return None


def clean_data(df):
    """
    Apply data cleaning transformations:
      1. Cast data types properly
      2. Drop null rows (any nulls in OHLCV columns)
      3. Remove exact duplicate rows
      4. Fix date format
      5. Filter outliers (> 20% daily price change)
      6. Validate logical constraints (high >= low, etc.)
    """
    print("[→] Cleaning data...")
    initial_count = df.count()
    print(f"    Initial rows: {initial_count:,}")

    # ── Step 1: Ensure proper data types ──
    df = (
        df
        .withColumn("date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
        .withColumn("open", F.col("Open").cast(DoubleType()))
        .withColumn("high", F.col("High").cast(DoubleType()))
        .withColumn("low", F.col("Low").cast(DoubleType()))
        .withColumn("close", F.col("Close").cast(DoubleType()))
        .withColumn("volume", F.col("Volume").cast(LongType()))
        .drop("Date", "Open", "High", "Low", "Close", "Volume")
    )

    # ── Step 2: Drop rows with any null values in key columns ──
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    after_null = df.count()
    print(f"    After null removal: {after_null:,} (dropped {initial_count - after_null})")

    # ── Step 3: Remove duplicate rows ──
    df = df.dropDuplicates(["symbol", "date"])
    after_dedup = df.count()
    print(f"    After deduplication: {after_dedup:,} (dropped {after_null - after_dedup})")

    # ── Step 4: Validate logical constraints ──
    # high must be >= low, all prices > 0, volume >= 0
    df = df.filter(
        (F.col("high") >= F.col("low")) &
        (F.col("open") > 0) &
        (F.col("close") > 0) &
        (F.col("high") > 0) &
        (F.col("low") > 0) &
        (F.col("volume") >= 0)
    )
    after_validate = df.count()
    print(f"    After validation: {after_validate:,} (dropped {after_dedup - after_validate})")

    # ── Step 5: Filter outliers — price change > 20% in one day ──
    from pyspark.sql.window import Window

    window = Window.partitionBy("symbol").orderBy("date")
    df = df.withColumn("prev_close", F.lag("close").over(window))
    df = df.withColumn(
        "daily_change_pct",
        F.when(
            F.col("prev_close").isNotNull() & (F.col("prev_close") > 0),
            F.abs((F.col("close") - F.col("prev_close")) / F.col("prev_close") * 100)
        ).otherwise(0.0)
    )

    # Keep rows where change is within threshold (or it's the first row)
    df = df.filter(
        (F.col("daily_change_pct") <= MAX_DAILY_CHANGE_PCT) |
        (F.col("prev_close").isNull())
    )

    # Drop helper columns
    df = df.drop("prev_close", "daily_change_pct")
    after_outlier = df.count()
    print(f"    After outlier removal: {after_outlier:,} (dropped {after_validate - after_outlier})")

    # ── Step 6: Sort by symbol and date ──
    df = df.orderBy("symbol", "date")

    # ── Summary ──
    total_dropped = initial_count - after_outlier
    print(f"\n[✓] Cleaning complete: {after_outlier:,} rows retained "
          f"({total_dropped:,} rows dropped, "
          f"{total_dropped / max(initial_count, 1) * 100:.1f}%)")

    return df


def write_silver_layer(df, output_path: str):
    """
    Write cleaned data to Silver layer as Parquet, partitioned by symbol.
    """
    try:
        print(f"\n[→] Writing Silver layer to: {output_path}")

        df.write \
            .mode("overwrite") \
            .partitionBy("symbol") \
            .parquet(output_path)

        print(f"[✓] Silver layer written successfully")
        print(f"    Format   : Parquet (Snappy compression)")
        print(f"    Partition: by symbol")

    except Exception as e:
        print(f"[✗] Failed to write Silver layer: {e}")

        # Fallback: write locally
        local_silver = "./data/silver"
        print(f"[→] Falling back to local path: {local_silver}")
        df.write \
            .mode("overwrite") \
            .partitionBy("symbol") \
            .parquet(local_silver)
        print(f"[✓] Silver layer written locally to {local_silver}")


def run_cleaning():
    """Main entry point: run the full cleaning pipeline."""
    spark = None
    try:
        spark = get_spark_session("SparkCleaning")

        # Read Bronze data
        df = read_bronze_data(spark)
        if df is None:
            return

        # Show sample before cleaning
        print("\n[→] Sample of raw data:")
        df.show(5, truncate=False)

        # Clean data
        df_clean = clean_data(df)

        # Show sample after cleaning
        print("\n[→] Sample of cleaned data:")
        df_clean.show(5, truncate=False)

        # Print schema
        print("\n[→] Silver layer schema:")
        df_clean.printSchema()

        # Per-symbol counts
        print("\n[→] Records per symbol:")
        df_clean.groupBy("symbol").count().orderBy("symbol").show()

        # Write to Silver layer
        write_silver_layer(df_clean, SILVER_LAYER)

    except Exception as e:
        print(f"[✗] Cleaning pipeline failed: {e}")
        raise
    finally:
        if spark:
            spark.stop()
            print("[✓] SparkSession stopped.")


if __name__ == "__main__":
    run_cleaning()
