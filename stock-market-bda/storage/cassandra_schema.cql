-- ══════════════════════════════════════════════════════════════
-- Cassandra Schema — Stock Market BDA
-- Creates keyspace and tables for predictions, model metrics,
-- and live streaming ticks.
-- ══════════════════════════════════════════════════════════════

-- ──────────── Keyspace ────────────
CREATE KEYSPACE IF NOT EXISTS stock_prediction
WITH replication = {
    'class': 'SimpleStrategy',
    'replication_factor': 1
}
AND durable_writes = true;

USE stock_prediction;

-- ══════════════════════════════════════════════════════════════
-- TABLE 1: Predictions
-- Stores model predictions per stock symbol with timestamps
-- ══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS predictions (
    symbol          TEXT,
    prediction_time TIMESTAMP,
    predicted_price DOUBLE,
    actual_price    DOUBLE,
    signal          TEXT,       -- 'BUY' / 'HOLD' / 'SELL'
    confidence      DOUBLE,
    model_used      TEXT,
    PRIMARY KEY (symbol, prediction_time)
) WITH CLUSTERING ORDER BY (prediction_time DESC)
  AND comment = 'Stock price predictions and signals'
  AND default_time_to_live = 7776000;  -- 90 days TTL

-- ══════════════════════════════════════════════════════════════
-- TABLE 2: Model Metrics
-- Tracks performance metrics for each trained model
-- ══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS model_metrics (
    model       TEXT,
    trained_at  TIMESTAMP,
    accuracy    DOUBLE,
    f1_score    DOUBLE,
    mae         DOUBLE,
    rmse        DOUBLE,
    PRIMARY KEY (model, trained_at)
) WITH CLUSTERING ORDER BY (trained_at DESC)
  AND comment = 'ML model performance metrics';

-- ══════════════════════════════════════════════════════════════
-- TABLE 3: Live Ticks
-- Real-time stock ticks from Kafka Spark Streaming
-- ══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS live_ticks (
    symbol      TEXT,
    tick_time   TIMESTAMP,
    open_price  DOUBLE,
    high_price  DOUBLE,
    low_price   DOUBLE,
    close_price DOUBLE,
    volume      BIGINT,
    avg_close_5min DOUBLE,
    PRIMARY KEY (symbol, tick_time)
) WITH CLUSTERING ORDER BY (tick_time DESC)
  AND default_time_to_live = 604800   -- 7 days TTL
  AND comment = 'Live streaming stock ticks';

-- ══════════════════════════════════════════════════════════════
-- TABLE 4: Sentiment Scores
-- Aggregated sentiment per symbol per day
-- ══════════════════════════════════════════════════════════════

CREATE TABLE IF NOT EXISTS sentiment_scores (
    symbol       TEXT,
    score_date   DATE,
    tweet_count  INT,
    avg_polarity DOUBLE,
    PRIMARY KEY (symbol, score_date)
) WITH CLUSTERING ORDER BY (score_date DESC)
  AND comment = 'Daily sentiment analysis scores';

-- ══════════════════════════════════════════════════════════════
-- INDEXES: Secondary indexes for common queries
-- ══════════════════════════════════════════════════════════════

CREATE INDEX IF NOT EXISTS idx_predictions_signal
  ON predictions (signal);

CREATE INDEX IF NOT EXISTS idx_predictions_model
  ON predictions (model_used);

CREATE INDEX IF NOT EXISTS idx_metrics_accuracy
  ON model_metrics (accuracy);

-- ══════════════════════════════════════════════════════════════
-- VERIFICATION: Describe tables
-- ══════════════════════════════════════════════════════════════

DESCRIBE TABLES;
DESCRIBE TABLE predictions;
DESCRIBE TABLE model_metrics;
DESCRIBE TABLE live_ticks;
