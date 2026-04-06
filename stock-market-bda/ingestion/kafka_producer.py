"""
══════════════════════════════════════════════════════════════
 Kafka Producer — Real-Time Stock Tick Streaming
 Fetches live stock prices via yfinance and publishes JSON
 messages to the Kafka topic "stock-ticks" every 5 seconds.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import time
from datetime import datetime

import yfinance as yf
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.kafka_config import (
    PRODUCER_CONFIG, STOCK_TICKS_TOPIC, STOCK_SYMBOLS
)

load_dotenv()

# ── Constants ──
PUBLISH_INTERVAL = 5  # seconds between tick publishes
MAX_RETRIES = 10
RETRY_DELAY = 5


def create_producer():
    """
    Create a Kafka producer with retry logic.
    Retries connection up to MAX_RETRIES times.
    """
    from kafka import KafkaProducer

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            producer = KafkaProducer(**PRODUCER_CONFIG)
            print(f"[✓] Kafka producer connected (attempt {attempt})")
            return producer
        except Exception as e:
            print(f"[✗] Producer connection failed (attempt {attempt}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
            else:
                raise ConnectionError("Could not connect to Kafka broker.")


def fetch_live_tick(symbol: str) -> dict:
    """
    Fetch the latest stock data for a given symbol using yfinance.

    Returns a dict with OHLCV data and metadata.
    """
    try:
        ticker = yf.Ticker(symbol)

        # Get intraday data (1-minute intervals, last 1 day)
        hist = ticker.history(period="1d", interval="1m")

        if hist.empty:
            # Fallback: get last available daily data
            hist = ticker.history(period="5d", interval="1d")

        if hist.empty:
            print(f"[⚠] No data available for {symbol}")
            return None

        latest = hist.iloc[-1]

        tick = {
            "symbol": symbol,
            "timestamp": datetime.now().isoformat(),
            "open": round(float(latest["Open"]), 2),
            "high": round(float(latest["High"]), 2),
            "low": round(float(latest["Low"]), 2),
            "close": round(float(latest["Close"]), 2),
            "volume": int(latest["Volume"]),
        }
        return tick

    except Exception as e:
        print(f"[✗] Error fetching data for {symbol}: {e}")
        return None


def on_send_success(record_metadata):
    """Callback for successful message delivery."""
    print(
        f"    → Sent to {record_metadata.topic} "
        f"[partition={record_metadata.partition}, "
        f"offset={record_metadata.offset}]"
    )


def on_send_error(exc):
    """Callback for message delivery failure."""
    print(f"    [✗] Delivery failed: {exc}")


def stream_stock_ticks():
    """
    Main loop: continuously fetch live ticks for all configured
    stock symbols and publish them to Kafka.
    """
    producer = create_producer()
    print(f"\n{'═' * 55}")
    print(f"  Streaming Stock Ticks → Kafka Topic: '{STOCK_TICKS_TOPIC}'")
    print(f"  Symbols: {STOCK_SYMBOLS}")
    print(f"  Interval: every {PUBLISH_INTERVAL}s")
    print(f"{'═' * 55}\n")

    tick_count = 0

    try:
        while True:
            for symbol in STOCK_SYMBOLS:
                tick = fetch_live_tick(symbol)

                if tick:
                    # Send message to Kafka with symbol as key
                    producer.send(
                        STOCK_TICKS_TOPIC,
                        key=symbol,
                        value=tick
                    ).add_callback(on_send_success).add_errback(on_send_error)

                    tick_count += 1
                    print(
                        f"[{tick_count}] {symbol} | "
                        f"Close={tick['close']} | "
                        f"Vol={tick['volume']:,} | "
                        f"{tick['timestamp']}"
                    )

            # Flush to ensure all messages are sent
            producer.flush()
            print(f"    ── Sleeping {PUBLISH_INTERVAL}s ──\n")
            time.sleep(PUBLISH_INTERVAL)

    except KeyboardInterrupt:
        print("\n[!] Streaming stopped by user.")
    except Exception as e:
        print(f"[✗] Streaming error: {e}")
    finally:
        producer.close()
        print("[✓] Kafka producer closed.")


if __name__ == "__main__":
    stream_stock_ticks()
