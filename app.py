import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import requests
import json

st.title("KRW Exchange Rate Forecasting Dashboard")

# Sidebar pentru selecții
st.sidebar.header("Model Selection")
model_choice = st.sidebar.selectbox("Choose Model", ["XGBoost", "Prophet", "ARIMA", "LSTM"])

st.sidebar.header("Prediction Settings")
days_ahead = st.sidebar.slider("Days to Forecast", 1, 30, 7)

# Funcție pentru a obține predicții de la API
def get_predictions(model, days):
    try:
        response = requests.post("http://localhost:8000/predict", json={"model": model, "days": days})
        return response.json()
    except:
        return {"error": "API not available"}

# Buton pentru predicție
if st.sidebar.button("Generate Forecast"):
    with st.spinner("Generating forecast..."):
        result = get_predictions(model_choice, days_ahead)
        if "error" in result:
            st.error(result["error"])
        else:
            st.success("Forecast generated!")
            st.write("Predicted values:", result.get("predictions", []))

# Afișare grafic
st.header("Forecast Visualization")
# Placeholder pentru grafic
fig, ax = plt.subplots()
ax.plot([1, 2, 3], [1, 4, 2])  # Placeholder
st.pyplot(fig)

# Tabel cu rezultate
st.header("Model Performance")
try:
    metrics = pd.read_csv("results/metrics_results_optimized.csv")
    st.dataframe(metrics)
except:
    st.write("Metrics not available")

st.write("Dashboard under development...")