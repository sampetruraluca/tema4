import pandas as pd


def load_data(filepath):
    df = pd.read_csv(filepath)

    # Conversie dată
    df["Date"] = pd.to_datetime(df["Date"])

    # Sortare cronologică
    df = df.sort_values("Date").reset_index(drop=True)

    return df


def create_features(df):
    df = df.copy()

    # Lag features
    df["lag_1"] = df["Value"].shift(1)
    df["lag_2"] = df["Value"].shift(2)
    df["lag_3"] = df["Value"].shift(3)

    # Calendar features
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["month"] = df["Date"].dt.month

    # Rolling mean
    df["rolling_mean_7"] = df["Value"].rolling(window=7).mean()
    df["rolling_mean_14"] = df["Value"].rolling(window=14).mean()

    # Eliminăm valorile NaN
    df = df.dropna().reset_index(drop=True)

    return df


def train_test_split(df, test_days=14):
    train = df.iloc[:-test_days]
    test = df.iloc[-test_days:]

    return train, test


if __name__ == "__main__":
    filepath = "data/exchange_rates_krw.csv"

    df = load_data(filepath)
    df = create_features(df)

    train, test = train_test_split(df)

    print("Train size:", len(train))
    print("Test size:", len(test))

    print("\nTrain sample:")
    print(train.head())

    print("\nTest sample:")
    print(test.head())