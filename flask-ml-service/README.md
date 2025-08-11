# Flask ML Service

This is a Flask-based machine learning service for stock trend prediction. It uses pre-trained models (LSTM, XGBoost, ARIMA) to predict short-term stock trends.

## Folder Structure

```
flask-ml-service/
├── app.py               # Main Flask application
├── models/              # Pre-trained ML models
├── services/            # Business logic for predictions
├── static/              # Static files (if needed)
├── templates/           # HTML templates (if needed)
├── tests/               # Unit tests
└── README.md            # Project documentation
```

## Features
- Predicts short-term stock trends using ML models.
- Exposes REST API endpoints for predictions.

## Setup
1. Install dependencies:
   ```bash
   pip install flask
   ```

2. Run the Flask application:
   ```bash
   python app.py
   ```

3. Access the prediction endpoint:
   ```
   GET /predict?symbol=<stock_symbol>
   ```