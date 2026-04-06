"""
══════════════════════════════════════════════════════════════
 Write to Cassandra — Prediction Persistence
 Accepts prediction dicts and inserts them into the
 Cassandra 'predictions' table with retry logic.
══════════════════════════════════════════════════════════════
"""

import os
import sys
import time
from datetime import datetime

from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

# ══════════════════════ Configuration ══════════════════════

MAX_RETRIES = 3
RETRY_DELAY = 5

# Cached session
_cluster = None
_session = None


def get_session():
    """Get or create a Cassandra session with caching."""
    global _cluster, _session

    if _session is None or _session.is_shutdown:
        from config.cassandra_config import get_cassandra_session
        _cluster, _session = get_cassandra_session()

    return _session


def write_prediction(prediction: dict) -> bool:
    """
    Insert a single prediction into Cassandra with retry logic.

    Args:
        prediction: dict with keys:
            - symbol, predicted_price, actual_price,
            - signal, confidence, model_used, timestamp

    Returns:
        True if insert succeeded, False otherwise.
    """
    query = """
        INSERT INTO predictions (
            symbol, prediction_time, predicted_price,
            actual_price, signal, confidence, model_used
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
    """

    # Parse timestamp
    ts = prediction.get("timestamp")
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts)
        except ValueError:
            ts = datetime.now()
    elif ts is None:
        ts = datetime.now()

    parameters = (
        prediction.get("symbol", "UNKNOWN"),
        ts,
        prediction.get("predicted_price", 0.0),
        prediction.get("actual_price", 0.0),
        prediction.get("signal", "HOLD"),
        prediction.get("confidence", 0.0),
        prediction.get("model_used", "LSTM + XGBoost"),
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            session = get_session()
            session.execute(query, parameters)
            print(f"[✓] Prediction saved: {prediction['symbol']} → "
                  f"₹{prediction.get('predicted_price', 0):.2f} "
                  f"({prediction.get('signal', 'N/A')})")
            return True

        except Exception as e:
            print(f"[✗] Write attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES:
                print(f"    Retrying in {RETRY_DELAY}s...")
                # Reset session for retry
                _cluster = None
                _session = None
                time.sleep(RETRY_DELAY)
            else:
                print("[✗] All write attempts exhausted.")
                return False


def write_batch_predictions(predictions: list) -> int:
    """
    Insert multiple predictions into Cassandra.

    Args:
        predictions: List of prediction dicts.

    Returns:
        Number of successfully written predictions.
    """
    success_count = 0

    for pred in predictions:
        if write_prediction(pred):
            success_count += 1

    print(f"\n[✓] Batch write: {success_count}/{len(predictions)} predictions saved")
    return success_count


def read_predictions(symbol: str, limit: int = 10) -> list:
    """
    Read recent predictions for a symbol from Cassandra.

    Args:
        symbol: Stock ticker symbol.
        limit:  Maximum number of records to return.

    Returns:
        List of prediction dicts.
    """
    query = """
        SELECT symbol, prediction_time, predicted_price,
               actual_price, signal, confidence, model_used
        FROM predictions
        WHERE symbol = %s
        LIMIT %s
    """

    try:
        session = get_session()
        rows = session.execute(query, (symbol, limit))

        results = []
        for row in rows:
            results.append({
                "symbol": row.symbol,
                "prediction_time": row.prediction_time.isoformat() if row.prediction_time else None,
                "predicted_price": row.predicted_price,
                "actual_price": row.actual_price,
                "signal": row.signal,
                "confidence": row.confidence,
                "model_used": row.model_used,
            })

        return results

    except Exception as e:
        print(f"[✗] Read failed: {e}")
        return []


def close():
    """Close the Cassandra connection."""
    global _cluster, _session
    from config.cassandra_config import close_connection
    if _cluster and _session:
        close_connection(_cluster, _session)
        _cluster = None
        _session = None


if __name__ == "__main__":
    # Test write and read
    test_prediction = {
        "symbol": "RELIANCE",
        "predicted_price": 2875.50,
        "actual_price": 2850.00,
        "signal": "BUY",
        "confidence": 0.87,
        "model_used": "LSTM + XGBoost",
        "timestamp": datetime.now().isoformat()
    }

    print("[→] Testing Cassandra write...")
    write_prediction(test_prediction)

    print("\n[→] Testing Cassandra read...")
    results = read_predictions("RELIANCE", limit=5)
    for r in results:
        print(f"    {r['symbol']} | ₹{r['predicted_price']} | {r['signal']} | {r['confidence']}")

    close()
