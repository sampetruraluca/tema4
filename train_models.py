import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

from data_processing import load_data, create_features, train_test_split


def train_xgboost(train_df, test_df, params=None):
    feature_cols = [
        "lag_1",
        "lag_2",
        "lag_3",
        "day_of_week",
        "month",
        "rolling_mean_7",
        "rolling_mean_14"
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["Value"]

    X_test = test_df[feature_cols]

    if params is None:
        params = {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.05
        }

    model = XGBRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        objective="reg:squarederror",
        random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return model, predictions


def train_prophet(train_df, test_df):
    prophet_train = train_df[["Date", "Value"]].rename(
        columns={"Date": "ds", "Value": "y"}
    )

    model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
    model.fit(prophet_train)

    future = test_df[["Date"]].rename(columns={"Date": "ds"})
    forecast = model.predict(future)

    predictions = forecast["yhat"].values

    return model, predictions, forecast


def train_arima(train_df, test_df):
    y_train = train_df["Value"]

    model = ARIMA(y_train, order=(5, 1, 0))
    fitted_model = model.fit()

    predictions = fitted_model.forecast(steps=len(test_df))

    return fitted_model, predictions.values


def train_lstm(train_df, test_df, seq_length=7, epochs=50, batch_size=32):
    # Folosim doar valoarea pentru LSTM simplu
    data = train_df["Value"].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)
    
    # Creez secvențe
    X_train, y_train = [], []
    for i in range(seq_length, len(data_scaled)):
        X_train.append(data_scaled[i-seq_length:i, 0])
        y_train.append(data_scaled[i, 0])
    
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    
    # Model LSTM
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    
    # Predicții pentru test
    test_data = test_df["Value"].values.reshape(-1, 1)
    test_scaled = scaler.transform(test_data)
    
    X_test = []
    for i in range(seq_length, len(test_scaled)):
        X_test.append(test_scaled[i-seq_length:i, 0])
    
    if len(X_test) == 0:
        # Dacă test_df e prea mic, folosesc ultimul din train
        last_seq = data_scaled[-seq_length:].flatten()
        X_test = [last_seq]
    
    X_test = np.array(X_test).reshape((len(X_test), seq_length, 1))
    predictions_scaled = model.predict(X_test, verbose=0)
    predictions = scaler.inverse_transform(predictions_scaled).flatten()
    
    # Dacă nu avem suficiente predicții, umplem cu ultimul
    if len(predictions) < len(test_df):
        predictions = np.append(predictions, [predictions[-1]] * (len(test_df) - len(predictions)))
    
    return model, predictions, scaler


if __name__ == "__main__":
    filepath = "data/exchange_rates_krw.csv"

    df = load_data(filepath)
    df = create_features(df)
    train_df, test_df = train_test_split(df, test_days=14)

    print("Antrenez XGBoost...")
    xgb_model, xgb_preds = train_xgboost(train_df, test_df)
    print("Predicții XGBoost:")
    print(xgb_preds)

    print("\nAntrenez Prophet...")
    prophet_model, prophet_preds, prophet_forecast = train_prophet(train_df, test_df)
    print("Predicții Prophet:")
    print(prophet_preds)

    print("\nAntrenez ARIMA...")
    arima_model, arima_preds = train_arima(train_df, test_df)
    print("Predicții ARIMA:")
    print(arima_preds)

    print("\nAntrenez LSTM...")
    lstm_model, lstm_preds, scaler = train_lstm(train_df, test_df)
    print("Predicții LSTM:")
    print(lstm_preds)