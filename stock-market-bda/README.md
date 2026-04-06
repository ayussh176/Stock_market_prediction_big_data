# Stock Market Prediction Using Historical Big Data Analytics

This project is a comprehensive Big Data Analytics pipeline for stock market prediction. It ingests historical and real-time stock data, processes it at scale using distributed systems, and applies Machine Learning models to predict future prices and generate trading signals.

---

## 🛠️ Tech Stack & Architecture

- **Apache Hadoop (HDFS)** — Distributed storage layer (Bronze, Silver, Gold).
- **Apache Spark & PySpark** — Data processing, cleaning, feature engineering, and Structured Streaming.
- **Apache Hive** — SQL querying on HDFS for analytics.
- **Apache Kafka** — Real-time stream of stock ticks.
- **Apache Cassandra** — NoSQL storage for predictions, model metrics, and live data.
- **Machine Learning (Keras/TensorFlow & XGBoost)** — Deep LSTM neural network for price prediction; XGBoost for Buy/Hold/Sell signal classification.
- **Python Data Stack** — Pandas, NumPy, Scikit-learn, yfinance, Tweepy, TextBlob.
- **FastAPI** — RESTful API to expose model predictions.
- **Plotly Dash** — Interactive real-time dashboard.
- **Docker Compose** — Local orchestration of the entire big data cluster.

---

## 📋 Prerequisites

Before running the project, assure you have the following installed on your system:
- **Docker** & **Docker Compose** (with at least 8GB of RAM allocated).
- **Python 3.10+**
- Git (optional, for cloning)

---

## 🚀 Step-by-Step Setup & Run Instructions

### 1. Download / Clone the Repository
Open a terminal and navigate to your desired directory:
```bash
cd d:\BDA\stock-market-bda
```

### 2. Start the Big Data Cluster
This spins up Zookeeper, Kafka, Hadoop NameNode/DataNode, Hive Metastore, Spark Master/Worker, and Cassandra locally.
```bash
docker-compose up -d
```
*(Wait 1-2 minutes for all services (especially Cassandra) to become healthy. Check `docker ps`)*

### 3. Install Python Dependencies
It's recommended to create a virtual environment first:
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
pip install -r requirements.txt
```

### 4. Fetch Historical Data (Bronze Layer)
Download 10 years of OHLCV data using `yfinance`.
```bash
python ingestion/fetch_historical.py
```

### 5. Upload to HDFS
Load the downloaded data into the Hadoop Distributed File System.
```bash
python storage/hdfs_upload.py
```

### 6. Initialize Database Schemas
**(a) Hive (HDFS Schema):**
Run the Hive queries to create the external tables. Execute this inside the Hive container or locally if `hive` is configured:
```bash
docker exec -it hive-metastore hive -f /user/hive/warehouse/stock_db/hive_schema.sql
# Or run manually by copying the SQL into a Hive session.
# Alternatively, if you have hive installed locally:
# hive -f storage/hive_schema.sql
```
*(Note: To easily run the SQL, you can connect to HiveServer2 via DBeaver on localhost:10000 or execute `docker exec -it spark-master spark-sql` and paste the SQL).*

**(b) Cassandra (NoSQL Schema):**
Initialize the Keyspace and Prediction tables.
```bash
docker exec -i cassandra cqlsh < storage/cassandra_schema.cql
```

### 7. Run Data Pipeline & Train ML Models
This will run PySpark cleaning, feature engineering, and train the LSTM and XGBoost models.
```bash
python models/train_pipeline.py
```
*(This may take a while as it trains both Deep Learning and Ensemble ML models).*

### 8. Start Real-time Data Streaming
Begin pushing live stock data (simulated 1-min intervals via yfinance) into Kafka. Leave this running in a separate terminal.
```bash
python ingestion/kafka_producer.py
```

Optional: You can also start the Spark Streaming job to consume from Kafka and write to Cassandra:
```bash
python processing/spark_streaming.py
```

### 9. Launch the Prediction API (FastAPI)
Expose the trained models via REST API. Open a new terminal.
```bash
python api/main.py
```
*The API is available at `http://localhost:8000` (`/docs` for Swagger UI).*

### 10. Open the Real-time Dashboard (Plotly Dash)
Start the interactive dashboard. Open a new terminal.
```bash
python visualization/dashboard.py
```
*The dashboard is available at `http://localhost:8050`.*

---

## 🌐 API Usage & Examples

FastAPI exposes several routes. Try these `curl` commands in your terminal once the API (`main.py`) is running:

**Health Check:**
```bash
curl http://localhost:8000/health
```

**Get Live Prediction:**
```bash
curl http://localhost:8000/predict/RELIANCE.NS
```
*Response Example:*
```json
{
  "status": "success",
  "data": {
    "symbol": "RELIANCE.NS",
    "predicted_price": 2945.30,
    "actual_price": 2915.00,
    "signal": "BUY",
    "confidence": 0.892,
    "timestamp": "2024-04-06T12:00:00",
    "model_used": "LSTM + XGBoost"
  }
}
```

**Get Prediction History:**
```bash
curl "http://localhost:8000/history/RELIANCE?limit=5"
```

**Get ML Model Metrics:**
```bash
curl http://localhost:8000/metrics
```

---

## 🖼️ Expected Outputs & Visualizations

When you successfully run the project, expect the following outputs:

1. **Terminal Logs**: Detailed progress output during the Data Cleaning and Feature Engineering PySpark jobs (Bronze → Silver → Gold layers).
2. **Model Metrics (Terminal/Cassandra/API)**: A table comparing ARIMA, Linear Regression, Random Forest, XGBoost, and LSTM, highlighting the best performer.
3. **API Results**: JSON payloads providing BUY/SELL/HOLD signals and model confidence.
4. **Dashboard**: An interactive GUI (`http://localhost:8050`) showing:
   - A candlestick chart overlayed with Bollinger bands.
   - A line graph comparing the actual price versus the LSTM prediction.
   - An RSI indicator sub-plot for Technical Analysis.
   - A live, 30-sec auto-refresh table of Cassandra-persisted signals.
   - Quick KPI cards for Day Change, Latest Signal, and Current Price.

*(Detailed images available via `python visualization/plot_predictions.py` which saves PNGs to `./output/`)*
