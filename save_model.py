import joblib
import json
from data_processing import load_data, create_features, train_test_split
from train_models import train_xgboost

filepath = "data/exchange_rates_krw.csv"

df = load_data(filepath)
df = create_features(df)
train_df, test_df = train_test_split(df)

# Încarc parametrii optimizați cu GridSearch (cel mai bun)
with open("results/best_params_xgboost_grid.json", "r") as f:
    params = json.load(f)

model, preds = train_xgboost(train_df, test_df, params)

joblib.dump(model, "models/best_model.pkl")

print("Model XGBoost optimizat salvat în models/best_model.pkl")