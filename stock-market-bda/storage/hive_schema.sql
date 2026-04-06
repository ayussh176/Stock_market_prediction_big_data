-- ══════════════════════════════════════════════════════════════
-- Hive Schema — Stock Market BDA
-- Creates database, external tables for OHLCV data and
-- sentiment data on HDFS, with partitions and Parquet format.
-- ══════════════════════════════════════════════════════════════

-- ──────────── Create Database ────────────
CREATE DATABASE IF NOT EXISTS stock_db
  COMMENT 'Stock Market Big Data Analytics Database'
  LOCATION '/user/hive/warehouse/stock_db';

USE stock_db;

-- ══════════════════════════════════════════════════════════════
-- TABLE 1: Raw OHLCV Data (Bronze Layer)
-- External table pointing to partitioned CSV data on HDFS
-- ══════════════════════════════════════════════════════════════

CREATE EXTERNAL TABLE IF NOT EXISTS stock_ohlcv_raw (
    `date`    STRING   COMMENT 'Trading date (YYYY-MM-DD)',
    open      DOUBLE   COMMENT 'Opening price',
    high      DOUBLE   COMMENT 'Highest price during the day',
    low       DOUBLE   COMMENT 'Lowest price during the day',
    close     DOUBLE   COMMENT 'Closing price',
    volume    BIGINT   COMMENT 'Number of shares traded'
)
PARTITIONED BY (
    symbol     STRING  COMMENT 'Stock ticker symbol (e.g., RELIANCE)',
    trade_year INT     COMMENT 'Year of trade for partitioning'
)
ROW FORMAT DELIMITED
    FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/user/stock/bronze'
TBLPROPERTIES (
    'skip.header.line.count' = '1',
    'serialization.null.format' = ''
);

-- Repair partitions to discover existing data
MSCK REPAIR TABLE stock_ohlcv_raw;

-- ══════════════════════════════════════════════════════════════
-- TABLE 2: Cleaned OHLCV Data (Silver Layer)
-- Parquet format for optimized analytical queries
-- ══════════════════════════════════════════════════════════════

CREATE EXTERNAL TABLE IF NOT EXISTS stock_ohlcv_clean (
    `date`    STRING   COMMENT 'Trading date (YYYY-MM-DD)',
    open      DOUBLE   COMMENT 'Opening price (cleaned)',
    high      DOUBLE   COMMENT 'Day high (cleaned)',
    low       DOUBLE   COMMENT 'Day low (cleaned)',
    close     DOUBLE   COMMENT 'Closing price (cleaned)',
    volume    BIGINT   COMMENT 'Trade volume (cleaned)'
)
PARTITIONED BY (
    symbol    STRING   COMMENT 'Stock ticker symbol'
)
STORED AS PARQUET
LOCATION '/user/stock/silver'
TBLPROPERTIES (
    'parquet.compression' = 'SNAPPY'
);

MSCK REPAIR TABLE stock_ohlcv_clean;

-- ══════════════════════════════════════════════════════════════
-- TABLE 3: Feature-Engineered Data (Gold Layer)
-- Contains technical indicators for ML model training
-- ══════════════════════════════════════════════════════════════

CREATE EXTERNAL TABLE IF NOT EXISTS stock_features (
    `date`        STRING   COMMENT 'Trading date',
    open          DOUBLE   COMMENT 'Opening price',
    high          DOUBLE   COMMENT 'Day high',
    low           DOUBLE   COMMENT 'Day low',
    close         DOUBLE   COMMENT 'Closing price',
    volume        BIGINT   COMMENT 'Trade volume',
    rsi_14        DOUBLE   COMMENT 'Relative Strength Index (14-day)',
    macd          DOUBLE   COMMENT 'MACD line',
    macd_signal   DOUBLE   COMMENT 'MACD signal line',
    macd_hist     DOUBLE   COMMENT 'MACD histogram',
    bb_upper      DOUBLE   COMMENT 'Bollinger Band upper',
    bb_middle     DOUBLE   COMMENT 'Bollinger Band middle (SMA 20)',
    bb_lower      DOUBLE   COMMENT 'Bollinger Band lower',
    ema_50        DOUBLE   COMMENT 'Exponential Moving Average (50-day)',
    ema_200       DOUBLE   COMMENT 'Exponential Moving Average (200-day)',
    obv           DOUBLE   COMMENT 'On-Balance Volume',
    close_lag_1   DOUBLE   COMMENT 'Previous day close',
    close_lag_5   DOUBLE   COMMENT 'Close price 5 days ago',
    close_lag_10  DOUBLE   COMMENT 'Close price 10 days ago'
)
PARTITIONED BY (
    symbol        STRING   COMMENT 'Stock ticker symbol'
)
STORED AS PARQUET
LOCATION '/user/stock/gold'
TBLPROPERTIES (
    'parquet.compression' = 'SNAPPY'
);

MSCK REPAIR TABLE stock_features;

-- ══════════════════════════════════════════════════════════════
-- TABLE 4: Sentiment Data
-- Twitter/X sentiment scores per stock per day
-- ══════════════════════════════════════════════════════════════

CREATE EXTERNAL TABLE IF NOT EXISTS sentiment_data (
    `date`        STRING   COMMENT 'Date of sentiment analysis',
    tweet_count   INT      COMMENT 'Number of tweets analyzed',
    avg_polarity  DOUBLE   COMMENT 'Average sentiment polarity (-1 to +1)'
)
PARTITIONED BY (
    symbol        STRING   COMMENT 'Stock ticker symbol'
)
ROW FORMAT DELIMITED
    FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION '/user/stock/sentiment'
TBLPROPERTIES (
    'skip.header.line.count' = '1'
);

MSCK REPAIR TABLE sentiment_data;

-- ══════════════════════════════════════════════════════════════
-- VIEWS: Useful analytical views
-- ══════════════════════════════════════════════════════════════

-- Latest prices per symbol
CREATE OR REPLACE VIEW latest_prices AS
SELECT symbol, `date`, close, volume
FROM stock_ohlcv_clean
WHERE `date` = (
    SELECT MAX(`date`) FROM stock_ohlcv_clean sc
    WHERE sc.symbol = stock_ohlcv_clean.symbol
);

-- Daily returns calculation
CREATE OR REPLACE VIEW daily_returns AS
SELECT
    symbol,
    `date`,
    close,
    close_lag_1,
    ROUND((close - close_lag_1) / close_lag_1 * 100, 2) AS daily_return_pct
FROM stock_features
WHERE close_lag_1 IS NOT NULL AND close_lag_1 > 0;

-- ══════════════════════════════════════════════════════════════
-- VERIFICATION: Show table details
-- ══════════════════════════════════════════════════════════════

SHOW TABLES IN stock_db;
DESCRIBE FORMATTED stock_ohlcv_raw;
DESCRIBE FORMATTED stock_features;
