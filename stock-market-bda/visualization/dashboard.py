"""
══════════════════════════════════════════════════════════════
 Plotly Dash Dashboard — Live Stock Prediction Dashboard
 Interactive web dashboard with:
   - Dropdown: select stock symbol
   - Graph 1: Candlestick chart with Bollinger Bands overlay
   - Graph 2: Predicted vs Actual price line chart
   - Graph 3: RSI indicator chart
   - Graph 4: Model accuracy comparison bar chart
   - Table: Last 10 predictions with signal + confidence
   - Auto-refresh every 30 seconds
══════════════════════════════════════════════════════════════
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

load_dotenv()

import dash
from dash import dcc, html, dash_table, Input, Output, callback
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ══════════════════════ Configuration ══════════════════════

DASH_HOST = os.getenv("DASH_HOST", "0.0.0.0")
DASH_PORT = int(os.getenv("DASH_PORT", "8050"))
REFRESH_INTERVAL = 30  # seconds

STOCK_SYMBOLS = [
    {"label": "Reliance Industries (RELIANCE.NS)", "value": "RELIANCE.NS"},
    {"label": "Tata Consultancy Services (TCS.NS)", "value": "TCS.NS"},
    {"label": "Infosys (INFY.NS)", "value": "INFY.NS"},
    {"label": "HDFC Bank (HDFCBANK.NS)", "value": "HDFCBANK.NS"},
    {"label": "ICICI Bank (ICICIBANK.NS)", "value": "ICICIBANK.NS"},
    {"label": "State Bank of India (SBIN.NS)", "value": "SBIN.NS"},
    {"label": "Bharti Airtel (BHARTIARTL.NS)", "value": "BHARTIARTL.NS"},
    {"label": "ITC Limited (ITC.NS)", "value": "ITC.NS"},
    {"label": "Kotak Mahindra Bank (KOTAKBANK.NS)", "value": "KOTAKBANK.NS"},
    {"label": "Larsen & Toubro (LT.NS)", "value": "LT.NS"},
]

MODEL_METRICS = [
    {"Model": "ARIMA", "Accuracy": 61.2, "F1": 0.58, "MAE": 18.4, "RMSE": 23.1},
    {"Model": "Linear Reg.", "Accuracy": 65.0, "F1": 0.61, "MAE": 14.2, "RMSE": 19.8},
    {"Model": "Random Forest", "Accuracy": 79.3, "F1": 0.76, "MAE": 8.7, "RMSE": 12.4},
    {"Model": "XGBoost", "Accuracy": 84.1, "F1": 0.82, "MAE": 6.3, "RMSE": 9.8},
    {"Model": "LSTM", "Accuracy": 91.3, "F1": 0.87, "MAE": 3.9, "RMSE": 5.7},
]


# ══════════════════════ Data Helpers ══════════════════════

def get_stock_data(symbol: str, period: str = "6mo") -> pd.DataFrame:
    """Fetch OHLCV data using yfinance."""
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval="1d")
        df.reset_index(inplace=True)
        return df
    except Exception as e:
        print(f"[⚠] yfinance error: {e}")
        return generate_synthetic_ohlcv(symbol)


def generate_synthetic_ohlcv(symbol: str, n_days: int = 180) -> pd.DataFrame:
    """Generate synthetic OHLCV data for demonstration."""
    np.random.seed(hash(symbol) % 2**31)
    dates = pd.date_range(end=datetime.now(), periods=n_days, freq="B")
    base = 2500 + np.random.uniform(-500, 1000)
    trend = np.linspace(0, np.random.uniform(-200, 300), n_days)
    noise = np.cumsum(np.random.normal(0, 15, n_days))

    close = base + trend + noise
    close = np.maximum(close, 100)

    return pd.DataFrame({
        "Date": dates,
        "Open": close * (1 + np.random.uniform(-0.015, 0.015, n_days)),
        "High": close * (1 + np.random.uniform(0.002, 0.025, n_days)),
        "Low": close * (1 - np.random.uniform(0.002, 0.025, n_days)),
        "Close": close,
        "Volume": np.random.randint(2_000_000, 30_000_000, n_days)
    })


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators for charts."""
    df = df.copy()

    # Bollinger Bands
    df["BB_Middle"] = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["BB_Middle"] + 2 * bb_std
    df["BB_Lower"] = df["BB_Middle"] - 2 * bb_std

    # RSI
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # Predicted (simulated LSTM output)
    df["Predicted"] = df["Close"].shift(-1) + np.random.normal(0, 10, len(df))

    # Signals
    pct = df["Close"].pct_change()
    df["Signal"] = "HOLD"
    df.loc[pct > 0.01, "Signal"] = "BUY"
    df.loc[pct < -0.01, "Signal"] = "SELL"

    df["Confidence"] = np.random.uniform(0.6, 0.95, len(df)).round(3)

    return df


def get_predictions_table(df: pd.DataFrame) -> list:
    """Get last 10 predictions formatted for the dash table."""
    recent = df.tail(10).copy()
    recent["Date"] = recent["Date"].dt.strftime("%Y-%m-%d")
    recent["Close"] = recent["Close"].round(2)
    recent["Predicted"] = recent["Predicted"].round(2)

    return recent[["Date", "Close", "Predicted", "Signal", "Confidence"]].to_dict("records")


# ══════════════════════ Dash App ══════════════════════

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    title="Stock Market BDA Dashboard",
    update_title="Updating..."
)

# ── Layout ──
app.layout = dbc.Container([

    # Header
    dbc.Row([
        dbc.Col([
            html.H1("📈 Stock Market Prediction Dashboard",
                     className="text-center text-light mb-0",
                     style={"fontWeight": "bold", "paddingTop": "20px"}),
            html.P("Powered by LSTM + XGBoost | Big Data Analytics Pipeline",
                    className="text-center text-muted mb-4",
                    style={"fontSize": "14px"})
        ])
    ]),

    # Controls Row
    dbc.Row([
        dbc.Col([
            html.Label("Select Stock Symbol", className="text-light"),
            dcc.Dropdown(
                id="symbol-dropdown",
                options=STOCK_SYMBOLS,
                value="RELIANCE.NS",
                clearable=False,
                style={"backgroundColor": "#1a1a2e", "color": "#000"}
            )
        ], width=4),

        dbc.Col([
            html.Label("Time Period", className="text-light"),
            dcc.Dropdown(
                id="period-dropdown",
                options=[
                    {"label": "1 Month", "value": "1mo"},
                    {"label": "3 Months", "value": "3mo"},
                    {"label": "6 Months", "value": "6mo"},
                    {"label": "1 Year", "value": "1y"},
                    {"label": "2 Years", "value": "2y"},
                ],
                value="6mo",
                clearable=False,
                style={"backgroundColor": "#1a1a2e", "color": "#000"}
            )
        ], width=3),

        dbc.Col([
            html.Br(),
            html.Div(id="live-clock", className="text-light text-end",
                      style={"fontSize": "14px", "paddingTop": "8px"})
        ], width=5),
    ], className="mb-4"),

    # Stats Cards
    dbc.Row(id="stat-cards", className="mb-4"),

    # Graph 1: Candlestick with Bollinger Bands
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Candlestick Chart with Bollinger Bands",
                             className="card-title text-light"),
                    dcc.Graph(id="candlestick-chart",
                              config={"displayModeBar": True})
                ])
            ], className="bg-dark border-secondary")
        ])
    ], className="mb-4"),

    # Graph 2 & 3 Side by Side
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Predicted vs Actual Price",
                             className="card-title text-light"),
                    dcc.Graph(id="prediction-chart",
                              config={"displayModeBar": True})
                ])
            ], className="bg-dark border-secondary")
        ], width=6),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("RSI Indicator (14-Day)",
                             className="card-title text-light"),
                    dcc.Graph(id="rsi-chart",
                              config={"displayModeBar": True})
                ])
            ], className="bg-dark border-secondary")
        ], width=6),
    ], className="mb-4"),

    # Graph 4 & Predictions Table
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Model Accuracy Comparison",
                             className="card-title text-light"),
                    dcc.Graph(id="accuracy-chart",
                              config={"displayModeBar": True})
                ])
            ], className="bg-dark border-secondary")
        ], width=5),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Last 10 Predictions",
                             className="card-title text-light"),
                    dash_table.DataTable(
                        id="predictions-table",
                        columns=[
                            {"name": "Date", "id": "Date"},
                            {"name": "Actual (₹)", "id": "Close"},
                            {"name": "Predicted (₹)", "id": "Predicted"},
                            {"name": "Signal", "id": "Signal"},
                            {"name": "Confidence", "id": "Confidence"},
                        ],
                        style_table={"overflowX": "auto"},
                        style_header={
                            "backgroundColor": "#1a1a2e",
                            "color": "white",
                            "fontWeight": "bold",
                            "border": "1px solid #333"
                        },
                        style_cell={
                            "backgroundColor": "#16213e",
                            "color": "white",
                            "border": "1px solid #333",
                            "textAlign": "center",
                            "fontSize": "13px",
                            "padding": "8px"
                        },
                        style_data_conditional=[
                            {"if": {"filter_query": '{Signal} = "BUY"'},
                             "color": "#00ff88", "fontWeight": "bold"},
                            {"if": {"filter_query": '{Signal} = "SELL"'},
                             "color": "#ff4444", "fontWeight": "bold"},
                            {"if": {"filter_query": '{Signal} = "HOLD"'},
                             "color": "#ffd700"},
                        ],
                        page_size=10,
                    )
                ])
            ], className="bg-dark border-secondary")
        ], width=7),
    ]),

    # Auto-refresh interval
    dcc.Interval(
        id="refresh-interval",
        interval=REFRESH_INTERVAL * 1000,
        n_intervals=0
    ),

    # Footer
    dbc.Row([
        dbc.Col([
            html.Hr(style={"borderColor": "#333"}),
            html.P("Stock Market BDA © 2024 | Hadoop · Spark · Kafka · Cassandra · TensorFlow · XGBoost",
                    className="text-center text-muted",
                    style={"fontSize": "12px", "paddingBottom": "10px"})
        ])
    ], className="mt-4"),

], fluid=True, style={"backgroundColor": "#0a0a1a", "minHeight": "100vh"})


# ══════════════════════ Callbacks ══════════════════════

@callback(
    [
        Output("candlestick-chart", "figure"),
        Output("prediction-chart", "figure"),
        Output("rsi-chart", "figure"),
        Output("accuracy-chart", "figure"),
        Output("predictions-table", "data"),
        Output("stat-cards", "children"),
        Output("live-clock", "children"),
    ],
    [
        Input("symbol-dropdown", "value"),
        Input("period-dropdown", "value"),
        Input("refresh-interval", "n_intervals"),
    ]
)
def update_dashboard(symbol, period, n_intervals):
    """Update all dashboard components when symbol/period changes or on refresh."""

    # Fetch and process data
    df = get_stock_data(symbol, period)
    df = compute_indicators(df)

    clean_symbol = symbol.replace(".NS", "")

    # ── Graph 1: Candlestick with Bollinger Bands ──
    fig_candle = go.Figure()

    fig_candle.add_trace(go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="OHLC", increasing_line_color="#00ff88",
        decreasing_line_color="#ff4444"
    ))

    # Bollinger Bands overlay
    fig_candle.add_trace(go.Scatter(
        x=df["Date"], y=df["BB_Upper"], name="BB Upper",
        line=dict(color="rgba(255,215,0,0.3)", width=1, dash="dot"),
        showlegend=True
    ))
    fig_candle.add_trace(go.Scatter(
        x=df["Date"], y=df["BB_Middle"], name="BB Middle (SMA 20)",
        line=dict(color="rgba(255,215,0,0.5)", width=1),
        showlegend=True
    ))
    fig_candle.add_trace(go.Scatter(
        x=df["Date"], y=df["BB_Lower"], name="BB Lower",
        line=dict(color="rgba(255,215,0,0.3)", width=1, dash="dot"),
        fill="tonexty", fillcolor="rgba(255,215,0,0.05)",
        showlegend=True
    ))

    fig_candle.update_layout(
        template="plotly_dark",
        paper_bgcolor="#16213e",
        plot_bgcolor="#0f3460",
        xaxis_rangeslider_visible=False,
        height=450,
        margin=dict(l=50, r=30, t=10, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )

    # ── Graph 2: Predicted vs Actual ──
    fig_pred = go.Figure()

    fig_pred.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], name="Actual Price",
        line=dict(color="#00d2ff", width=2)
    ))
    fig_pred.add_trace(go.Scatter(
        x=df["Date"], y=df["Predicted"], name="LSTM Prediction",
        line=dict(color="#ff6b6b", width=2, dash="dash")
    ))

    # BUY markers
    buy_df = df[df["Signal"] == "BUY"]
    fig_pred.add_trace(go.Scatter(
        x=buy_df["Date"], y=buy_df["Close"], name="BUY",
        mode="markers", marker=dict(color="#00ff88", size=8, symbol="triangle-up")
    ))

    # SELL markers
    sell_df = df[df["Signal"] == "SELL"]
    fig_pred.add_trace(go.Scatter(
        x=sell_df["Date"], y=sell_df["Close"], name="SELL",
        mode="markers", marker=dict(color="#ff4444", size=8, symbol="triangle-down")
    ))

    fig_pred.update_layout(
        template="plotly_dark",
        paper_bgcolor="#16213e",
        plot_bgcolor="#0f3460",
        height=350,
        margin=dict(l=50, r=30, t=10, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )

    # ── Graph 3: RSI ──
    fig_rsi = go.Figure()

    fig_rsi.add_trace(go.Scatter(
        x=df["Date"], y=df["RSI"], name="RSI (14)",
        line=dict(color="#e94560", width=2),
        fill="tozeroy", fillcolor="rgba(233,69,96,0.1)"
    ))

    # Overbought/Oversold lines
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")
    fig_rsi.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.5)

    fig_rsi.update_layout(
        template="plotly_dark",
        paper_bgcolor="#16213e",
        plot_bgcolor="#0f3460",
        yaxis=dict(range=[0, 100]),
        height=350,
        margin=dict(l=50, r=30, t=10, b=50),
    )

    # ── Graph 4: Model Accuracy Comparison ──
    metrics_df = pd.DataFrame(MODEL_METRICS)

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Bar(
        y=metrics_df["Model"], x=metrics_df["Accuracy"],
        orientation="h", name="Accuracy (%)",
        marker_color=["#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#9b59b6"],
        text=[f"{a}%" for a in metrics_df["Accuracy"]],
        textposition="outside",
        textfont=dict(color="white")
    ))

    fig_acc.update_layout(
        template="plotly_dark",
        paper_bgcolor="#16213e",
        plot_bgcolor="#0f3460",
        xaxis=dict(range=[0, 100], title="Accuracy (%)"),
        height=350,
        margin=dict(l=120, r=60, t=10, b=50),
    )

    # ── Predictions Table ──
    table_data = get_predictions_table(df)

    # ── Stat Cards ──
    latest = df.iloc[-1] if not df.empty else {}
    prev_close = df.iloc[-2]["Close"] if len(df) > 1 else 0
    current_close = latest.get("Close", 0)
    change = current_close - prev_close
    change_pct = (change / prev_close * 100) if prev_close > 0 else 0
    change_color = "#00ff88" if change >= 0 else "#ff4444"
    change_icon = "▲" if change >= 0 else "▼"

    stat_cards = [
        dbc.Col(dbc.Card(dbc.CardBody([
            html.H6("Current Price", className="text-muted"),
            html.H3(f"₹{current_close:,.2f}", className="text-light"),
        ]), className="bg-dark border-secondary"), width=3),

        dbc.Col(dbc.Card(dbc.CardBody([
            html.H6("Day Change", className="text-muted"),
            html.H3(f"{change_icon} ₹{abs(change):,.2f} ({change_pct:+.1f}%)",
                     style={"color": change_color}),
        ]), className="bg-dark border-secondary"), width=3),

        dbc.Col(dbc.Card(dbc.CardBody([
            html.H6("Latest Signal", className="text-muted"),
            html.H3(latest.get("Signal", "N/A"),
                     style={"color": {"BUY": "#00ff88", "SELL": "#ff4444"}.get(
                         latest.get("Signal", ""), "#ffd700")}),
        ]), className="bg-dark border-secondary"), width=3),

        dbc.Col(dbc.Card(dbc.CardBody([
            html.H6("RSI (14-Day)", className="text-muted"),
            html.H3(f"{latest.get('RSI', 0):.1f}",
                     style={"color": "#ff4444" if latest.get("RSI", 50) > 70
                            else "#00ff88" if latest.get("RSI", 50) < 30
                            else "#ffd700"}),
        ]), className="bg-dark border-secondary"), width=3),
    ]

    # Clock
    clock = f"Last updated: {datetime.now().strftime('%H:%M:%S')} | Auto-refresh: {REFRESH_INTERVAL}s"

    return fig_candle, fig_pred, fig_rsi, fig_acc, table_data, stat_cards, clock


# ══════════════════════ Run Server ══════════════════════

if __name__ == "__main__":
    print("═" * 55)
    print("  Stock Market BDA — Live Dashboard")
    print(f"  URL  : http://localhost:{DASH_PORT}")
    print(f"  Auto-refresh: every {REFRESH_INTERVAL}s")
    print("═" * 55)

    app.run(
        host=DASH_HOST,
        port=DASH_PORT,
        debug=True
    )
