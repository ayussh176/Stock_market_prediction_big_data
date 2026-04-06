"""
══════════════════════════════════════════════════════════════
 Training Pipeline — End-to-End ML Orchestrator
 Orchestrates the full training workflow:
   1. Spark Cleaning (Bronze → Silver)
   2. Feature Engineering (Silver → Gold)
   3. LSTM Training → Save model
   4. XGBoost Training → Save model
   5. Model Evaluation → Comparison table
   6. Write metrics to Cassandra
══════════════════════════════════════════════════════════════
"""

import os
import sys
import time
from datetime import datetime

from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()


def run_step(step_num: int, step_name: str, func, *args, **kwargs):
    """
    Execute a pipeline step with timing and error handling.

    Args:
        step_num:  Step number for display.
        step_name: Human-readable step name.
        func:      Function to execute.
    """
    print(f"\n{'═' * 60}")
    print(f"  STEP {step_num}: {step_name}")
    print(f"{'═' * 60}")

    start_time = time.time()
    result = None

    try:
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        print(f"\n  [✓] Step {step_num} completed in {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n  [✗] Step {step_num} failed after {elapsed:.1f}s: {e}")
        print(f"      Continuing to next step...")

    return result


def step_1_cleaning():
    """Step 1: Run Spark data cleaning (Bronze → Silver)."""
    from processing.spark_cleaning import run_cleaning
    run_cleaning()


def step_2_feature_engineering():
    """Step 2: Run feature engineering (Silver → Gold)."""
    from processing.feature_engineering import run_feature_engineering
    run_feature_engineering()


def step_3_train_lstm():
    """Step 3: Train LSTM model."""
    from models.lstm_model import train_lstm
    model, history = train_lstm()
    return model, history


def step_4_train_xgboost():
    """Step 4: Train XGBoost classifier."""
    from models.xgboost_model import train_xgboost
    model, le = train_xgboost()
    return model, le


def step_5_evaluate():
    """Step 5: Evaluate and compare all models."""
    from models.evaluate_models import evaluate_all_models
    metrics = evaluate_all_models()
    return metrics


def step_6_write_metrics(metrics: dict):
    """Step 6: Write model metrics to Cassandra."""
    try:
        from config.cassandra_config import get_cassandra_session, execute_query, close_connection

        cluster, session = get_cassandra_session()

        for model_name, model_metrics in metrics.items():
            query = """
                INSERT INTO model_metrics (model, trained_at, accuracy, f1_score, mae, rmse)
                VALUES (%s, %s, %s, %s, %s, %s)
            """
            execute_query(
                session, query,
                parameters=(
                    model_name,
                    datetime.now(),
                    model_metrics.get("accuracy", 0.0),
                    model_metrics.get("f1", 0.0),
                    model_metrics.get("mae", 0.0),
                    model_metrics.get("rmse", 0.0)
                )
            )
            print(f"    → Saved metrics for: {model_name}")

        close_connection(cluster, session)
        print("[✓] All metrics written to Cassandra")

    except Exception as e:
        print(f"[⚠] Could not write to Cassandra: {e}")
        print("    Metrics are printed above for reference.")


def run_full_pipeline():
    """
    Execute the full training pipeline end-to-end.
    """
    pipeline_start = time.time()

    print("\n" + "▓" * 60)
    print("▓" + " " * 58 + "▓")
    print("▓  STOCK MARKET BDA — FULL TRAINING PIPELINE          ▓")
    print("▓" + " " * 58 + "▓")
    print("▓" * 60)
    print(f"\n  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Steps: 6")

    # Step 1: Data Cleaning
    run_step(1, "Spark Data Cleaning (Bronze → Silver)", step_1_cleaning)

    # Step 2: Feature Engineering
    run_step(2, "Feature Engineering (Silver → Gold)", step_2_feature_engineering)

    # Step 3: LSTM Training
    lstm_result = run_step(3, "LSTM Model Training", step_3_train_lstm)

    # Step 4: XGBoost Training
    xgb_result = run_step(4, "XGBoost Model Training", step_4_train_xgboost)

    # Step 5: Model Evaluation
    metrics = run_step(5, "Model Evaluation & Comparison", step_5_evaluate)

    # Step 6: Write Metrics to Cassandra
    if metrics:
        run_step(6, "Write Metrics to Cassandra", step_6_write_metrics, metrics)

    # ── Pipeline Summary ──
    total_time = time.time() - pipeline_start

    print("\n" + "▓" * 60)
    print("▓" + " " * 58 + "▓")
    print("▓  PIPELINE COMPLETE                                  ▓")
    print("▓" + " " * 58 + "▓")
    print("▓" * 60)
    print(f"\n  Total time    : {total_time:.1f}s ({total_time / 60:.1f} min)")
    print(f"  Finished at   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Check if models were saved
    lstm_path = os.getenv("LSTM_MODEL_PATH", "./models/saved/lstm_stock.h5")
    xgb_path = os.getenv("XGBOOST_MODEL_PATH", "./models/saved/xgboost_signal.pkl")

    print(f"\n  LSTM model    : {'✓' if os.path.exists(lstm_path) else '✗'} {lstm_path}")
    print(f"  XGBoost model : {'✓' if os.path.exists(xgb_path) else '✗'} {xgb_path}")

    print(f"\n  Next steps:")
    print(f"    1. Start Kafka producer : python ingestion/kafka_producer.py")
    print(f"    2. Start API server     : python api/main.py")
    print(f"    3. Start dashboard      : python visualization/dashboard.py")


if __name__ == "__main__":
    run_full_pipeline()
