"""
══════════════════════════════════════════════════════════════
 Historical Data Fetcher — 10 Years of OHLCV Data
 Downloads daily OHLCV data for Nifty50 top 10 stocks using
 yfinance and saves partitioned CSVs, then uploads to HDFS.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import time
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

# ══════════════════════ Configuration ══════════════════════

STOCK_SYMBOLS = os.getenv(
    "STOCK_SYMBOLS",
    "RELIANCE.NS,TCS.NS,INFY.NS,HDFCBANK.NS,ICICIBANK.NS,"
    "SBIN.NS,BHARTIARTL.NS,ITC.NS,KOTAKBANK.NS,LT.NS"
).split(",")

BRONZE_LAYER_LOCAL = os.getenv("BRONZE_LAYER_LOCAL", "./data/bronze")
HDFS_URL = os.getenv("HDFS_URL", "http://localhost:9870")
BRONZE_LAYER_HDFS = os.getenv("BRONZE_LAYER_HDFS", "/user/stock/bronze")

# Period: 10 years of daily data
PERIOD = "10y"
INTERVAL = "1d"


def download_stock_data(symbol: str) -> pd.DataFrame:
    """
    Download historical OHLCV data for a given stock symbol.

    Args:
        symbol: Yahoo Finance stock ticker (e.g., 'RELIANCE.NS')

    Returns:
        DataFrame with columns: Date, Open, High, Low, Close, Volume
    """
    try:
        print(f"[→] Downloading data for {symbol} ({PERIOD}, {INTERVAL})...")
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=PERIOD, interval=INTERVAL)

        if df.empty:
            print(f"[⚠] No data returned for {symbol}")
            return pd.DataFrame()

        # Reset index to make Date a column
        df.reset_index(inplace=True)

        # Standardize columns
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]]
        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        df["Symbol"] = symbol.replace(".NS", "").replace(".BO", "")

        # Add year column for partitioning
        df["Year"] = pd.to_datetime(df["Date"]).dt.year

        print(f"[✓] Downloaded {len(df)} records for {symbol}")
        return df

    except Exception as e:
        print(f"[✗] Failed to download {symbol}: {e}")
        return pd.DataFrame()


def save_partitioned_csv(df: pd.DataFrame, symbol: str):
    """
    Save data as partitioned CSV files organized by symbol and year.

    Structure: data/bronze/symbol=RELIANCE/year=2024/data.csv
    """
    if df.empty:
        return

    clean_symbol = symbol.replace(".NS", "").replace(".BO", "")

    for year, year_df in df.groupby("Year"):
        # Create partition directory
        partition_dir = os.path.join(
            BRONZE_LAYER_LOCAL,
            f"symbol={clean_symbol}",
            f"year={year}"
        )
        os.makedirs(partition_dir, exist_ok=True)

        # Save CSV
        filepath = os.path.join(partition_dir, "data.csv")
        year_df.drop(columns=["Year", "Symbol"], errors="ignore").to_csv(
            filepath, index=False
        )
        print(f"    → Saved: {filepath} ({len(year_df)} rows)")


def upload_to_hdfs(local_base: str, hdfs_base: str):
    """
    Upload all bronze layer CSVs to HDFS using the hdfs Python client.

    Args:
        local_base: Local directory containing partitioned data
        hdfs_base:  Target HDFS directory
    """
    try:
        from hdfs import InsecureClient
        client = InsecureClient(HDFS_URL, user="root")

        # Walk local directory and upload each file
        for root, dirs, files in os.walk(local_base):
            for file in files:
                if file.endswith(".csv"):
                    local_path = os.path.join(root, file)
                    # Construct corresponding HDFS path
                    relative_path = os.path.relpath(local_path, local_base)
                    hdfs_path = f"{hdfs_base}/{relative_path}".replace("\\", "/")

                    # Create parent dirs and upload
                    hdfs_dir = "/".join(hdfs_path.split("/")[:-1])
                    client.makedirs(hdfs_dir)
                    client.upload(hdfs_path, local_path, overwrite=True)
                    print(f"    → HDFS: {hdfs_path}")

        print(f"[✓] All files uploaded to HDFS: {hdfs_base}")

    except ImportError:
        print("[⚠] hdfs client not installed. Skipping HDFS upload.")
        print("    Install with: pip install hdfs")
    except Exception as e:
        print(f"[✗] HDFS upload failed: {e}")
        print("    Ensure Hadoop NameNode is running (docker-compose up)")


def fetch_all_historical():
    """
    Main pipeline: download all stock data and save locally.
    """
    print("═" * 60)
    print("  Historical Stock Data Ingestion Pipeline")
    print(f"  Symbols  : {len(STOCK_SYMBOLS)} stocks")
    print(f"  Period   : {PERIOD}")
    print(f"  Output   : {BRONZE_LAYER_LOCAL}")
    print("═" * 60)

    total_records = 0
    successful = 0
    failed = 0

    for i, symbol in enumerate(STOCK_SYMBOLS, 1):
        print(f"\n[{i}/{len(STOCK_SYMBOLS)}] Processing {symbol}")
        print("-" * 40)

        df = download_stock_data(symbol)

        if not df.empty:
            save_partitioned_csv(df, symbol)
            total_records += len(df)
            successful += 1
        else:
            failed += 1

        # Small delay to avoid rate limiting
        time.sleep(1)

    # ── Summary ──
    print("\n" + "═" * 60)
    print("  Ingestion Summary")
    print("═" * 60)
    print(f"  Total records  : {total_records:,}")
    print(f"  Successful     : {successful}/{len(STOCK_SYMBOLS)}")
    print(f"  Failed         : {failed}")
    print(f"  Local path     : {os.path.abspath(BRONZE_LAYER_LOCAL)}")
    print("═" * 60)

    # Attempt HDFS upload
    if total_records > 0:
        print("\n[→] Uploading to HDFS...")
        upload_to_hdfs(BRONZE_LAYER_LOCAL, BRONZE_LAYER_HDFS)

    return total_records


if __name__ == "__main__":
    fetch_all_historical()
