import mlflow
import os
from dotenv import load_dotenv

load_dotenv()

# MLflow server configuration
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
MLFLOW_ARTIFACT_ROOT = os.getenv('MLFLOW_ARTIFACT_ROOT', 'mlruns')

# Initialize MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Model registry configuration
MODEL_REGISTRY = {
    'linear': {
        'name': 'linear_regression_model',
        'description': 'Linear Regression for stock price prediction',
        'tags': ['regression', 'baseline']
    },
    'lstm': {
        'name': 'lstm_model',
        'description': 'LSTM Neural Network for stock price prediction',
        'tags': ['deep_learning', 'time_series']
    },
    'rf': {
        'name': 'random_forest_model',
        'description': 'Random Forest for stock price prediction',
        'tags': ['ensemble', 'tree_based']
    },
    'xgboost': {
        'name': 'xgboost_model',
        'description': 'XGBoost for stock price prediction',
        'tags': ['gradient_boosting', 'tree_based']
    },
    'prophet': {
        'name': 'prophet_model',
        'description': 'Facebook Prophet for stock price prediction',
        'tags': ['time_series', 'forecasting']
    },
    'ensemble': {
        'name': 'ensemble_model',
        'description': 'Ensemble of multiple models',
        'tags': ['ensemble', 'combination']
    }
}

def get_model_uri(model_type, version=None):
    """Get model URI from MLflow registry"""
    model_info = MODEL_REGISTRY.get(model_type)
    if not model_info:
        raise ValueError(f"Unknown model type: {model_type}")
    
    if version:
        return f"models:/{model_info['name']}/{version}"
    return f"models:/{model_info['name']}/latest"

def log_model(model, model_type, params, metrics, tags=None):
    """Log model to MLflow registry"""
    model_info = MODEL_REGISTRY.get(model_type)
    if not model_info:
        raise ValueError(f"Unknown model type: {model_type}")

    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({**model_info['tags'], **(tags or {})})
        mlflow.log_model(
            model,
            artifact_path=model_info['name'],
            registered_model_name=model_info['name']
        )
        return mlflow.active_run().info.run_id

def load_model(model_type, version=None):
    """Load model from MLflow registry"""
    model_uri = get_model_uri(model_type, version)
    return mlflow.pyfunc.load_model(model_uri)
