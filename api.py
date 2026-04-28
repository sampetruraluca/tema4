from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from data_processing import load_data, create_features, train_test_split
from train_models import train_xgboost, train_prophet, train_arima, train_lstm
import json

app = FastAPI(title="KRW Forecasting API")

class PredictionRequest(BaseModel):
    model: str
    days: int = 7

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        # Încarc datele
        filepath = "data/exchange_rates_krw.csv"
        df = load_data(filepath)
        df = create_features(df)
        train_df, test_df = train_test_split(df, test_days=request.days)
        
        if request.model == "XGBoost":
            # Încarc parametrii optimizați
            with open("results/best_params_xgboost_grid.json", "r") as f:
                params = json.load(f)
            model, preds = train_xgboost(train_df, test_df, params)
        elif request.model == "Prophet":
            model, preds, forecast = train_prophet(train_df, test_df)
        elif request.model == "ARIMA":
            model, preds = train_arima(train_df, test_df)
        elif request.model == "LSTM":
            model, preds, scaler = train_lstm(train_df, test_df)
        else:
            raise HTTPException(status_code=400, detail="Model not supported")
        
        return {"model": request.model, "predictions": preds.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def get_metrics():
    try:
        metrics = pd.read_csv("results/metrics_results_optimized.csv")
        return metrics.to_dict(orient="records")
    except:
        raise HTTPException(status_code=404, detail="Metrics not found")

@app.get("/health")
def health():
    return {"status": "OK"}