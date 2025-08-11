import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

# Train and predict using ARIMA
def predict_arima(symbol, data):
    model = ARIMA(data['Close'], order=(5, 1, 0))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=2)
    return [
        {"date": "2025-05-06", "predictedPrice": forecast[0]},
        {"date": "2025-05-07", "predictedPrice": forecast[1]}
    ]