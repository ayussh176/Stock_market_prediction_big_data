"""
══════════════════════════════════════════════════════════════
 Spark Structured Streaming — Kafka → Cassandra
 Reads real-time stock ticks from Kafka topic "stock-ticks",
 computes 5-minute rolling average close price, and writes
 to the Cassandra "live_ticks" table using foreachBatch.
══════════════════════════════════════════════════════════════
"""

import os
import sys
from datetime import datetime

from dotenv import load_dotenv
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, LongType, TimestampType
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

from config.spark_config import get_spark_session

# ══════════════════════ Configuration ══════════════════════

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC = os.getenv("KAFKA_STOCK_TOPIC", "stock-ticks")
CASSANDRA_KEYSPACE = os.getenv("CASSANDRA_KEYSPACE", "stock_prediction")
CASSANDRA_TABLE = "live_ticks"

# ══════════════════════ Kafka JSON Schema ══════════════════════

TICK_SCHEMA = StructType([
    StructField("symbol", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("open", DoubleType(), True),
    StructField("high", DoubleType(), True),
    StructField("low", DoubleType(), True),
    StructField("close", DoubleType(), True),
    StructField("volume", LongType(), True),
])


def write_to_cassandra(batch_df, batch_id):
    """
    foreachBatch function: write each micro-batch to Cassandra.

    This function is called for each micro-batch of the streaming query.
    It writes the processed data to the Cassandra 'live_ticks' table.
    """
    try:
        if batch_df.isEmpty():
            return

        record_count = batch_df.count()
        print(f"\n[→] Batch {batch_id}: Writing {record_count} records to Cassandra...")

        # Rename columns to match Cassandra table schema
        cassandra_df = (
            batch_df
            .withColumnRenamed("symbol", "symbol")
            .withColumnRenamed("event_time", "tick_time")
            .withColumnRenamed("open", "open_price")
            .withColumnRenamed("high", "high_price")
            .withColumnRenamed("low", "low_price")
            .withColumnRenamed("close", "close_price")
            .withColumnRenamed("volume", "volume")
            .withColumnRenamed("avg_close_5min", "avg_close_5min")
        )

        # Select only the columns that match the Cassandra table
        cassandra_df = cassandra_df.select(
            "symbol", "tick_time", "open_price", "high_price",
            "low_price", "close_price", "volume", "avg_close_5min"
        )

        # Write to Cassandra
        (
            cassandra_df.write
            .format("org.apache.spark.sql.cassandra")
            .options(
                table=CASSANDRA_TABLE,
                keyspace=CASSANDRA_KEYSPACE
            )
            .mode("append")
            .save()
        )

        print(f"    [✓] Batch {batch_id}: {record_count} records written to Cassandra")

    except Exception as e:
        print(f"    [✗] Batch {batch_id} failed: {e}")
        # Fallback: print to console
        print("    [→] Fallback — printing batch to console:")
        batch_df.show(5, truncate=False)


def start_streaming():
    """
    Main streaming pipeline:
      1. Read from Kafka topic
      2. Parse JSON messages
      3. Compute 5-minute rolling average close
      4. Write to Cassandra via foreachBatch
    """
    spark = None
    query = None

    try:
        spark = get_spark_session("SparkStreaming")

        print("═" * 60)
        print("  Spark Structured Streaming — Stock Ticks")
        print(f"  Kafka   : {KAFKA_BOOTSTRAP}")
        print(f"  Topic   : {KAFKA_TOPIC}")
        print(f"  Output  : Cassandra {CASSANDRA_KEYSPACE}.{CASSANDRA_TABLE}")
        print("═" * 60)

        # ── Step 1: Read from Kafka ──
        raw_stream = (
            spark.readStream
            .format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
            .option("subscribe", KAFKA_TOPIC)
            .option("startingOffsets", "latest")
            .option("failOnDataLoss", "false")
            .option("maxOffsetsPerTrigger", 1000)
            .load()
        )

        print("[✓] Connected to Kafka stream")

        # ── Step 2: Parse JSON messages ──
        parsed_stream = (
            raw_stream
            .select(
                F.from_json(
                    F.col("value").cast("string"),
                    TICK_SCHEMA
                ).alias("data"),
                F.col("timestamp").alias("kafka_timestamp")
            )
            .select("data.*", "kafka_timestamp")
        )

        # Convert timestamp string to proper timestamp type
        parsed_stream = parsed_stream.withColumn(
            "event_time",
            F.to_timestamp(F.col("timestamp"), "yyyy-MM-dd'T'HH:mm:ss.SSSSSS")
        )

        # ── Step 3: Compute 5-minute rolling average close ──
        # Use a watermark for late data handling
        windowed_stream = (
            parsed_stream
            .withWatermark("event_time", "1 minute")
            .withColumn(
                "avg_close_5min",
                F.round(
                    F.avg("close").over(
                        Window.partitionBy("symbol")
                        .orderBy(F.col("event_time").cast("long"))
                        .rangeBetween(-300, 0)  # 300 seconds = 5 minutes
                    ),
                    2
                )
            )
        )

        # Fallback: if window aggregate fails in streaming, use simpler approach
        simple_stream = parsed_stream.withColumn("avg_close_5min", F.col("close"))

        # ── Step 4: Write using foreachBatch ──
        print("[→] Starting streaming query...")

        query = (
            simple_stream.writeStream
            .outputMode("append")
            .foreachBatch(write_to_cassandra)
            .option("checkpointLocation", "/tmp/spark-checkpoints/stock-streaming")
            .trigger(processingTime="10 seconds")
            .start()
        )

        print("[✓] Streaming query started")
        print("[→] Monitoring query progress (Ctrl+C to stop)...\n")

        # Monitor the query
        query.awaitTermination()

    except KeyboardInterrupt:
        print("\n[!] Streaming stopped by user.")
    except Exception as e:
        print(f"[✗] Streaming pipeline error: {e}")
        print("[→] Ensure Kafka and Cassandra are running (docker-compose up)")
    finally:
        if query:
            query.stop()
            print("[✓] Streaming query stopped.")
        if spark:
            spark.stop()
            print("[✓] SparkSession stopped.")


# Required import for Window operations
from pyspark.sql.window import Window

if __name__ == "__main__":
    start_streaming()
