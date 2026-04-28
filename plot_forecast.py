import pandas as pd
import plotly.graph_objects as go

from data_processing import load_data, create_features, train_test_split
from train_models import train_arima


if __name__ == "__main__":
    filepath = "data/exchange_rates_krw.csv"

    # Încarcă și pregătește datele
    df = load_data(filepath)
    df = create_features(df)
    train_df, test_df = train_test_split(df, test_days=14)

    # Antrenează modelul câștigător
    arima_model, arima_preds = train_arima(train_df, test_df)

    # Date reale
    real_values = test_df["Value"].values
    dates = test_df["Date"]

    # Grafic
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates,
        y=real_values,
        mode="lines+markers",
        name="Valori reale"
    ))

    fig.add_trace(go.Scatter(
        x=dates,
        y=arima_preds,
        mode="lines+markers",
        name="Predicții ARIMA"
    ))

    fig.update_layout(
        title="Prognoza cursului valutar pentru 100 KRW - ARIMA",
        xaxis_title="Data",
        yaxis_title="Curs",
        template="plotly_white"
    )

    fig.show()