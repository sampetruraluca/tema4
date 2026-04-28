import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from data_processing import load_data, create_features, train_test_split
import json

def objective(trial):
    # Încarc datele și fac split intern pentru validare
    filepath = "data/exchange_rates_krw.csv"
    df = load_data(filepath)
    df = create_features(df)
    train_df, test_df = train_test_split(df, test_days=14)
    
    # Split suplimentar pentru validare (20% din train)
    val_size = int(len(train_df) * 0.2)
    val_df = train_df[-val_size:]
    train_sub = train_df[:-val_size]
    
    feature_cols = [
        "lag_1",
        "lag_2",
        "lag_3",
        "day_of_week",
        "month",
        "rolling_mean_7",
        "rolling_mean_14"
    ]
    
    X_train = train_sub[feature_cols]
    y_train = train_sub["Value"]
    X_val = val_df[feature_cols]
    y_val = val_df["Value"]
    
    # Sugerez parametrii
    n_estimators = trial.suggest_int('n_estimators', 50, 300)
    max_depth = trial.suggest_int('max_depth', 3, 10)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3)
    
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective="reg:squarederror",
        random_state=42
    )
    
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    
    return mae

if __name__ == "__main__":
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=50)
    
    print("Cei mai buni parametri Optuna:", study.best_params)
    print("Cel mai bun scor MAE:", study.best_value)
    
    # Salvez parametrii în JSON
    with open('results/best_params_xgboost_optuna.json', 'w') as f:
        json.dump(study.best_params, f)
    
    print("Parametrii au fost salvați în results/best_params_xgboost_optuna.json")