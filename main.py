
import yfinance as yf
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

TICKERS = [
    "AAPL",
    "MSFT",
    "TSLA",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "AMD",
    "NFLX",
    "INTC"
]

PERIOD = "60d"
INTERVAL = "5m"

SEQUENCE_LENGTH = 60
EPOCHS = 30
BATCH_SIZE = 32

FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]

MODEL_PATH = "stock_lstm(1).keras"
SCALER_PATH = "stock_scaler(1).pkl"

np.random.seed(42)
tf.random.set_seed(42)

def download_stock(ticker):

    print(f"\nDownloading {ticker}...")

    df = yf.download(
        ticker,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False
    )

    if df.empty:
        print(f"Failed to download {ticker}")
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[[
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]].copy()

    df = df.dropna()

    if len(df) < SEQUENCE_LENGTH + 21:
        print(f"Not enough data for {ticker}")
        return None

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

    print(f"{ticker}: {len(processed)} usable records")

    return processed

stock_data = []

for ticker in TICKERS:

    data = download_stock(ticker)

    if data is not None:
        stock_data.append(data)


if not stock_data:
    raise ValueError("No usable stock data downloaded.")

training_data = []
testing_data = []

for data in stock_data:

    split = int(len(data) * 0.8)

    training_data.append(data.iloc[:split])
    testing_data.append(data.iloc[split:])

scaler = MinMaxScaler(
    feature_range=(0, 1)
)

scaler.fit(
    pd.concat(training_data)[FEATURES]
)

joblib.dump(
    scaler,
    SCALER_PATH
)

print("\nScaler saved.")

def create_sequences(data, scaler):

    scaled = scaler.transform(
        data[FEATURES]
    )

    X = []
    y = []

    for i in range(SEQUENCE_LENGTH, len(scaled)):

        X.append(
            scaled[i - SEQUENCE_LENGTH:i]
        )

        y.append(
            scaled[i, FEATURES.index("Close")]
        )

    return np.array(X), np.array(y)

X_train_list = []
y_train_list = []

X_test_list = []
y_test_list = []

for train_df, test_df in zip(training_data, testing_data):

    X_train_company, y_train_company = create_sequences(
        train_df,
        scaler
    )

    test_context = pd.concat([
        train_df.iloc[-SEQUENCE_LENGTH:],
        test_df
    ])

    X_test_company, y_test_company = create_sequences(
        test_context,
        scaler
    )

    X_train_list.append(X_train_company)
    y_train_list.append(y_train_company)

    X_test_list.append(X_test_company)
    y_test_list.append(y_test_company)


X_train = np.concatenate(X_train_list)
y_train = np.concatenate(y_train_list)

X_test = np.concatenate(X_test_list)
y_test = np.concatenate(y_test_list)

print("\nDataset prepared.")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Input shape:", X_train.shape)

indices = np.random.permutation(len(X_train))

X_train = X_train[indices]
y_train = y_train[indices]

model = Sequential([

    Input(
        shape=(SEQUENCE_LENGTH, len(FEATURES))
    ),

    LSTM(
        64,
        return_sequences=True
    ),

    Dropout(0.2),

    LSTM(32),

    Dropout(0.2),

    Dense(16, activation="relu"),

    Dense(1)

])

model.compile(
    optimizer="adam",
    loss="mean_squared_error",
    metrics=["mae"]
)

model.summary()

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("\nStarting training...")

history = model.fit(

    X_train,
    y_train,

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    validation_data=(
        X_test,
        y_test
    ),

    shuffle=True,

    callbacks=[
        early_stopping
    ]

)

loss, mae = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nEvaluation Results")

print("Test Loss:", loss)
print("Test MAE (scaled):", mae)

model.save(MODEL_PATH)

print("\nModel saved:", MODEL_PATH)
print("Scaler saved:", SCALER_PATH)

print("\nTraining completed successfully.")
