from models.lstm_model import predict_lstm
from models.xgboost_model import predict_xgboost
from models.arima_model import predict_arima

def get_combined_predictions(symbol):
    lstm_predictions = predict_lstm(symbol)
    xgboost_predictions = predict_xgboost(symbol)
    arima_predictions = predict_arima(symbol)

    return {
        "symbol": symbol,
        "lstm": lstm_predictions,
        "xgboost": xgboost_predictions,
        "arima": arima_predictions
    }