# KRW Exchange Rate Forecasting

Proiect de prognoză a cursului KRW (Wonul Coreean) folosind modele ML.

## Modele Implementate
- XGBoost (optimizat cu Optuna/GridSearch)
- Prophet
- ARIMA
- LSTM

## Instalare
```bash
pip install -r requirements.txt
```

## Rulare
### Antrenare și Evaluare
```bash
python train_models.py
python evaluate_models.py
```

### Optimizare Parametri
```bash
python optimize_optuna.py
python optimize_gridsearch.py
```

### Salvare Model
```bash
python save_model.py
```

### API (FastAPI)
```bash
uvicorn api:app --reload
```
Accesează http://localhost:8000/docs pentru documentație.

### Dashboard (Streamlit)
```bash
streamlit run app.py
```

## Rezultate
Vezi `results/metrics_results_optimized.csv` pentru performanțe.

## Structură
- `data/`: Date brute
- `models/`: Modele salvate
- `results/`: Rezultate și parametri optimizați
- `notebooks/`: Analize suplimentare