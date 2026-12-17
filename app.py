
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import queue

import yfinance as yf
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.dates as mdates

MODEL_PATH = "stock_lstm.keras"
SCALER_PATH = "stock_scaler.pkl"

SEQUENCE_LENGTH = 60
GRAPH_POINTS = 78

FEATURES = ["Open", "High", "Low", "Close", "Volume"]

result_queue = queue.Queue()

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

except Exception as e:
    raise RuntimeError(
        f"Could not load model or scaler: {e}"
    )

def predict_stock(ticker):

    df = yf.download(
        ticker,
        period="5d",
        interval="5m",
        auto_adjust=True,
        progress=False
    )

    if df.empty:
        raise ValueError(
            "No market data available for this ticker."
        )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[FEATURES].copy()

    df = df.dropna()

    if len(df) < SEQUENCE_LENGTH + GRAPH_POINTS + 1:
        raise ValueError(
            "Not enough market data available."
        )

    previous_close = df["Close"].shift(1)

    processed = pd.DataFrame(index=df.index)

    processed["Open"] = (
        df["Open"] / previous_close - 1
    )

    processed["High"] = (
        df["High"] / previous_close - 1
    )

    processed["Low"] = (
        df["Low"] / previous_close - 1
    )

    processed["Close"] = (
        df["Close"] / previous_close - 1
    )

    rolling_volume = df["Volume"].rolling(20).mean()

    processed["Volume"] = (
        df["Volume"] / rolling_volume
    )

    processed = processed.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    scaled_data = scaler.transform(
        processed[FEATURES]
    )
    X = []

    for i in range(SEQUENCE_LENGTH, len(scaled_data)):

        X.append(
            scaled_data[i - SEQUENCE_LENGTH:i]
        )

    X = np.array(X, dtype=np.float32)

    predictions = model.predict(
        X,
        verbose=0
    )
    dummy = np.zeros(
        (len(predictions), len(FEATURES))
    )

    dummy[:, FEATURES.index("Close")] = (
        predictions.flatten()
    )

    predictions = scaler.inverse_transform(dummy)

    predicted_returns = predictions[
        :, FEATURES.index("Close")
    ]

    prediction_index = processed.index[SEQUENCE_LENGTH:]

    previous_prices = df["Close"].reindex(
        prediction_index
    ).shift(1)

    predicted_prices = (
        previous_prices.values *
        (1 + predicted_returns)
    )

    prediction_series = pd.Series(
        predicted_prices,
        index=prediction_index
    )

    latest_session = df.index[-1].date()

    actual = df[
        df.index.date == latest_session
    ]["Close"].iloc[-GRAPH_POINTS:]

    predicted = prediction_series.reindex(
        actual.index
    )

    valid = predicted.notna()

    actual = actual[valid]
    predicted = predicted[valid]

    if actual.empty:
        raise ValueError(
            "Could not generate predictions for the latest session."
        )

    predicted_aligned = predicted.shift(-1).dropna()
    actual_aligned = actual.reindex(predicted_aligned.index)

    return actual_aligned, predicted_aligned

def prediction_worker(ticker):

    try:

        actual, predicted = predict_stock(ticker)

        result_queue.put(
            ("success", actual, predicted)
        )

    except Exception as e:

        result_queue.put(
            ("error", str(e))
        )

root = tk.Tk()

root.title("Stock Price Predictor")
root.geometry("1100x700")
root.minsize(850, 550)
root.configure(bg="#f5f6f8")

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TButton",
    font=("Arial", 10),
    padding=8,
    background="#e5e7eb",
    foreground="#222222"
)

style.map(
    "TButton",
    background=[("active", "#d1d5db")]
)

style.configure(
    "TEntry",
    padding=7,
    font=("Arial", 11)
)

header = tk.Frame(root, bg="#f5f6f8")
header.pack(fill="x", padx=25, pady=(20, 10))

tk.Label(
    header,
    text="Stock Price Predictor",
    font=("Arial", 21, "bold"),
    fg="#202124",
    bg="#f5f6f8"
).pack(side="left")

style = ttk.Style(root)
# Some themes (like macOS 'aqua') ignore background changes on ttk widgets
style.theme_use("clam")
style.configure("Row.TFrame", background="#f5f6f8")

row = ttk.Frame(root, padding=10, style="Row.TFrame")
row.pack(fill="x", padx=25, pady=(0, 10))
tk.Label(
    row, text="Company Ticker", font=("Arial", 11), fg="#444444", bg="#f5f6f8"
).pack(side="left", padx=(0, 10))

options = [
    "AAPL",
    "MSFT",
    "TSLA",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "AMD",
    "NFLX",
    "INTC",
    "JPM",
    "CRM",
    "DIS"
]
ticker_entry = ttk.Combobox(row, values=options, state="readonly", width=15, height=8)
ticker_entry.set(options[0])
ticker_entry.pack(side="left", padx=5)

status_label = tk.Label(
    root,
    text="Enter a ticker to begin.",
    font=("Arial", 10),
    fg="#666666",
    bg="#f5f6f8"
)

status_label.pack(
    anchor="w",
    padx=30,
    pady=5
)

fig = Figure(
    figsize=(10, 5),
    dpi=100,
    facecolor="white"
)

ax = fig.add_subplot(111)
ax.set_facecolor("white")

ax.set_title(
    "Stock Price - Last Trading Day",
    fontsize=14,
    color="#222222",
    pad=15
)

ax.set_xlabel("Time", color="#555555")
ax.set_ylabel("Price", color="#555555")

ax.tick_params(colors="#555555")

ax.grid(
    True,
    color="#e5e7eb",
    alpha=0.8
)

for spine in ax.spines.values():
    spine.set_color("#dddddd")

canvas = FigureCanvasTkAgg(
    fig,
    master=root
)

canvas.get_tk_widget().pack(
    fill="both",
    expand=True,
    padx=25,
    pady=15
)

def update_graph(actual, predicted):

    ax.clear()
    ax.set_facecolor("white")

    ax.plot(
        actual.index,
        actual.values,
        color="#2563eb",
        linewidth=1.5,
        label="Actual Price"
    )

    ax.plot(
        predicted.index,
        predicted.values,
        color="#eab308",
        linewidth=1.5,
        label="Predicted Price"
    )


    all_prices = np.concatenate([
        actual.values,
        predicted.values
    ])

    min_price = np.min(all_prices)
    max_price = np.max(all_prices)

    price_range = max_price - min_price

    padding = max(
        price_range * 2,
        abs(max_price) * 0.001
    )

    ax.set_ylim(
        min_price - padding,
        max_price + padding
    )

    ax.set_title(
        f"{ticker_entry.get().upper()} - Last Trading Day",
        fontsize=14,
        color="#222222",
        pad=15
    )

    ax.set_xlabel("Time", color="#555555")
    ax.set_ylabel("Price", color="#555555")

    ax.tick_params(colors="#555555")

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M")
    )

    ax.legend(
        loc="upper left",
        frameon=False
    )

    ax.grid(
        True,
        color="#e5e7eb",
        alpha=0.8
    )

    for spine in ax.spines.values():
        spine.set_color("#dddddd")

    fig.autofmt_xdate()
    canvas.draw()

def start_prediction():

    ticker = ticker_entry.get().strip().upper()

    if not ticker:
        messagebox.showerror(
            "Error",
            "Please enter a ticker."
        )
        return

    predict_button.config(
        state="disabled"
    )

    status_label.config(
        text=f"Fetching 5-minute data for {ticker}...",
        fg="#d97706"
    )

    thread = threading.Thread(
        target=prediction_worker,
        args=(ticker,),
        daemon=True
    )

    thread.start()

def check_results():

    try:

        result = result_queue.get_nowait()

        if result[0] == "success":

            actual = result[1]
            predicted = result[2]

            update_graph(
                actual,
                predicted
            )

            status_label.config(
                text="Prediction completed successfully.",
                fg="#15803d"
            )

        else:

            messagebox.showerror(
                "Prediction Error",
                result[1]
            )

            status_label.config(
                text="Prediction failed.",
                fg="#dc2626"
            )

        predict_button.config(
            state="normal"
        )

    except queue.Empty:
        pass

    root.after(
        200,
        check_results
    )

predict_button = ttk.Button(
    row,
    text="Start Predicting",
    command=start_prediction
)

predict_button.pack(
    side="left",
    padx=15
)

root.after(200, check_results)

root.mainloop()
