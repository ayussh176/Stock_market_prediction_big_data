"""
══════════════════════════════════════════════════════════════
 Kafka Configuration — Producer & Consumer Settings
 Centralized Kafka configuration for the Stock Market BDA
 pipeline. All values sourced from environment variables.
══════════════════════════════════════════════════════════════
"""

import os
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ══════════════════════ Broker Settings ══════════════════════

BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

# ══════════════════════ Topic Names ══════════════════════

STOCK_TICKS_TOPIC = os.getenv("KAFKA_STOCK_TOPIC", "stock-ticks")
PREDICTIONS_TOPIC = "stock-predictions"
ALERTS_TOPIC = "stock-alerts"

# ══════════════════════ Consumer Config ══════════════════════

GROUP_ID = os.getenv("KAFKA_GROUP_ID", "stock-consumer-group")

CONSUMER_CONFIG = {
    "bootstrap_servers": BOOTSTRAP_SERVERS,
    "group_id": GROUP_ID,
    "auto_offset_reset": "latest",
    "enable_auto_commit": True,
    "auto_commit_interval_ms": 5000,
    "value_deserializer": lambda v: json.loads(v.decode("utf-8")),
    "key_deserializer": lambda k: k.decode("utf-8") if k else None,
    "max_poll_records": 100,
    "session_timeout_ms": 30000,
    "heartbeat_interval_ms": 10000,
}

# ══════════════════════ Producer Config ══════════════════════

PRODUCER_CONFIG = {
    "bootstrap_servers": BOOTSTRAP_SERVERS,
    "value_serializer": lambda v: json.dumps(v).encode("utf-8"),
    "key_serializer": lambda k: k.encode("utf-8") if k else None,
    "acks": "all",
    "retries": 5,
    "retry_backoff_ms": 500,
    "max_in_flight_requests_per_connection": 1,
    "linger_ms": 10,
    "batch_size": 16384,
}

# ══════════════════════ Stock Symbols ══════════════════════

STOCK_SYMBOLS = os.getenv(
    "STOCK_SYMBOLS",
    "RELIANCE.NS,TCS.NS,INFY.NS,HDFCBANK.NS"
).split(",")


def print_config():
    """Print current Kafka configuration for debugging."""
    print("═" * 50)
    print("  Kafka Configuration")
    print("═" * 50)
    print(f"  Bootstrap Servers : {BOOTSTRAP_SERVERS}")
    print(f"  Stock Ticks Topic : {STOCK_TICKS_TOPIC}")
    print(f"  Predictions Topic : {PREDICTIONS_TOPIC}")
    print(f"  Consumer Group    : {GROUP_ID}")
    print(f"  Stock Symbols     : {STOCK_SYMBOLS}")
    print("═" * 50)


if __name__ == "__main__":
    print_config()
