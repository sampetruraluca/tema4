import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, mean_absolute_error
from xgboost import XGBRegressor
from data_processing import load_data, create_features, train_test_split
import json

if __name__ == "__main__":
    # Încarc datele
    filepath = "data/exchange_rates_krw.csv"
    df = load_data(filepath)
    df = create_features(df)
    train_df, test_df = train_test_split(df, test_days=14)
    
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
    
    # Definesc grid-ul de parametri
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1]
    }
    
    model = XGBRegressor(objective="reg:squarederror", random_state=42)
    
    # GridSearch cu cross-validation (3-fold)
    grid_search = GridSearchCV(
        model, 
        param_grid, 
        cv=3, 
        scoring=make_scorer(mean_absolute_error, greater_is_better=False),  # Minimizăm MAE
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print("Cei mai buni parametri GridSearch:", grid_search.best_params_)
    print("Cel mai bun scor MAE:", -grid_search.best_score_)  # Negativ pentru greater_is_better=False
    
    # Salvez parametrii în JSON
    with open('results/best_params_xgboost_grid.json', 'w') as f:
        json.dump(grid_search.best_params_, f)
    
    print("Parametrii au fost salvați în results/best_params_xgboost_grid.json")