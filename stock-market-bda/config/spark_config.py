"""
══════════════════════════════════════════════════════════════
 Spark Configuration — SparkSession Factory
 Provides a configured SparkSession with Kafka & Cassandra
 connectors for the Stock Market BDA pipeline.
══════════════════════════════════════════════════════════════
"""

import os
from dotenv import load_dotenv
from pyspark.sql import SparkSession

# Load environment variables from .env
load_dotenv()


def get_spark_session(app_name: str = None) -> SparkSession:
    """
    Create and return a fully configured SparkSession.

    Includes:
      - Kafka Spark connector for structured streaming
      - Cassandra Spark connector for reading/writing Cassandra tables
      - Hive support for SQL-based queries on HDFS data
    """

    spark_master = os.getenv("SPARK_MASTER", "local[*]")
    app_name = app_name or os.getenv("SPARK_APP_NAME", "StockMarketBDA")
    cassandra_host = os.getenv("CASSANDRA_HOST", "localhost")
    cassandra_port = os.getenv("CASSANDRA_PORT", "9042")

    try:
        spark = (
            SparkSession.builder
            .appName(app_name)
            .master(spark_master)
            # ── Spark packages (Kafka + Cassandra connectors) ──
            .config(
                "spark.jars.packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1,"
                "com.datastax.spark:spark-cassandra-connector_2.12:3.5.0"
            )
            # ── Cassandra connection ──
            .config("spark.cassandra.connection.host", cassandra_host)
            .config("spark.cassandra.connection.port", cassandra_port)
            # ── Hive support ──
            .config("spark.sql.catalogImplementation", "hive")
            .config("spark.sql.warehouse.dir", "/user/hive/warehouse")
            # ── Performance tuning ──
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.driver.memory", "2g")
            .config("spark.executor.memory", "2g")
            .enableHiveSupport()
            .getOrCreate()
        )

        # Set log level to reduce verbosity
        spark.sparkContext.setLogLevel("WARN")
        print(f"[✓] SparkSession '{app_name}' created — master={spark_master}")
        return spark

    except Exception as e:
        print(f"[✗] Failed to create SparkSession: {e}")
        raise


if __name__ == "__main__":
    # Quick connectivity test
    session = get_spark_session("SparkConfigTest")
    print(f"    Spark version : {session.version}")
    print(f"    App name      : {session.sparkContext.appName}")
    print(f"    Master        : {session.sparkContext.master}")
    session.stop()
    print("[✓] SparkSession stopped successfully.")
