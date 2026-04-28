import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import json

from data_processing import load_data, create_features, train_test_split
from train_models import train_xgboost, train_prophet, train_arima, train_lstm


def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mape = mean_absolute_percentage_error(y_true, y_pred)

    return mae, rmse, mape


if __name__ == "__main__":
    filepath = "data/exchange_rates_krw.csv"

    df = load_data(filepath)
    df = create_features(df)
    train_df, test_df = train_test_split(df, test_days=14)

    y_true = test_df["Value"].values

    # Încarc parametrii optimizați
    with open("results/best_params_xgboost_optuna.json", "r") as f:
        optuna_params = json.load(f)
    
    with open("results/best_params_xgboost_grid.json", "r") as f:
        grid_params = json.load(f)

    print("Evaluez XGBoost cu parametri originali...")
    xgb_model_orig, xgb_preds_orig = train_xgboost(train_df, test_df)
    xgb_mae_orig, xgb_rmse_orig, xgb_mape_orig = evaluate_model(y_true, xgb_preds_orig)

    print("Evaluez XGBoost cu parametri Optuna...")
    xgb_model_optuna, xgb_preds_optuna = train_xgboost(train_df, test_df, optuna_params)
    xgb_mae_optuna, xgb_rmse_optuna, xgb_mape_optuna = evaluate_model(y_true, xgb_preds_optuna)

    print("Evaluez XGBoost cu parametri GridSearch...")
    xgb_model_grid, xgb_preds_grid = train_xgboost(train_df, test_df, grid_params)
    xgb_mae_grid, xgb_rmse_grid, xgb_mape_grid = evaluate_model(y_true, xgb_preds_grid)

    print("Evaluez Prophet...")
    prophet_model, prophet_preds, prophet_forecast = train_prophet(train_df, test_df)
    prophet_mae, prophet_rmse, prophet_mape = evaluate_model(y_true, prophet_preds)

    print("Evaluez ARIMA...")
    arima_model, arima_preds = train_arima(train_df, test_df)
    arima_mae, arima_rmse, arima_mape = evaluate_model(y_true, arima_preds)

    print("Evaluez LSTM...")
    lstm_model, lstm_preds, scaler = train_lstm(train_df, test_df)
    lstm_mae, lstm_rmse, lstm_mape = evaluate_model(y_true, lstm_preds)

    results = pd.DataFrame({
        "Model": ["XGBoost Original", "XGBoost Optuna", "XGBoost GridSearch", "Prophet", "ARIMA", "LSTM"],
        "MAE": [xgb_mae_orig, xgb_mae_optuna, xgb_mae_grid, prophet_mae, arima_mae, lstm_mae],
        "RMSE": [xgb_rmse_orig, xgb_rmse_optuna, xgb_rmse_grid, prophet_rmse, arima_rmse, lstm_rmse],
        "MAPE": [xgb_mape_orig, xgb_mape_optuna, xgb_mape_grid, prophet_mape, arima_mape, lstm_mape]
    })

    print("\nRezultate evaluare:")
    print(results)

    results.to_csv("results/metrics_results_optimized.csv", index=False)
    print("\nRezultatele au fost salvate în results/metrics_results_optimized.csv")