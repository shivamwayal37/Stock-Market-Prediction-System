import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import logging
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from xgboost import XGBRegressor
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from mlflow_config import log_model, get_model_uri
from model_versioning import ModelVersioning
import mlflow
import pickle
import os

logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, model_dir: str = 'trained_models'):
        """
        Initialize model trainer
        
        Args:
            model_dir: Directory to store trained models
        """
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.model_versioning = ModelVersioning()
        
    def train_linear_regression(self, X_train: np.ndarray, y_train: np.ndarray,
                              X_val: Optional[np.ndarray] = None,
                              y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train Linear Regression model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Dictionary containing model and metrics
        """
        try:
            model = LinearRegression()
            model.fit(X_train.reshape(X_train.shape[0], -1), y_train)
            
            # Calculate metrics
            train_metrics = self._calculate_metrics(model, X_train, y_train)
            if X_val is not None and y_val is not None:
                val_metrics = self._calculate_metrics(model, X_val, y_val)
            else:
                val_metrics = None
            
            # Log model to MLflow
            model_name = 'linear_regression_model'
            model_type = 'linear'
            
            log_model(
                model,
                model_type,
                params={'model_type': 'linear'},
                metrics={
                    'train_mse': train_metrics['mse'],
                    'train_r2': train_metrics['r2'],
                    'val_mse': val_metrics['mse'] if val_metrics else None,
                    'val_r2': val_metrics['r2'] if val_metrics else None
                }
            )
            
            return {
                'model': model,
                'model_type': model_type,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics
            }
            
        except Exception as e:
            logger.error(f"Error training Linear Regression: {str(e)}")
            raise

    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: Optional[np.ndarray] = None,
                  y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train LSTM model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Dictionary containing model and metrics
        """
        try:
            # Build LSTM model
            model = Sequential([
                LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
                Dropout(0.2),
                LSTM(32),
                Dropout(0.2),
                Dense(1)
            ])
            
            model.compile(optimizer='adam', loss='mse')
            
            # Train model
            history = model.fit(
                X_train,
                y_train,
                epochs=50,
                batch_size=32,
                validation_data=(X_val, y_val) if X_val is not None else None,
                callbacks=[tf.keras.callbacks.EarlyStopping(patience=5)]
            )
            
            # Calculate metrics
            train_metrics = self._calculate_metrics_lstm(model, X_train, y_train)
            if X_val is not None and y_val is not None:
                val_metrics = self._calculate_metrics_lstm(model, X_val, y_val)
            else:
                val_metrics = None
            
            # Log model to MLflow
            model_name = 'lstm_model'
            model_type = 'lstm'
            
            log_model(
                model,
                model_type,
                params={
                    'model_type': 'lstm',
                    'layers': [64, 32, 1],
                    'dropout': 0.2,
                    'epochs': 50,
                    'batch_size': 32
                },
                metrics={
                    'train_mse': train_metrics['mse'],
                    'train_r2': train_metrics['r2'],
                    'val_mse': val_metrics['mse'] if val_metrics else None,
                    'val_r2': val_metrics['r2'] if val_metrics else None
                }
            )
            
            return {
                'model': model,
                'model_type': model_type,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics
            }
            
        except Exception as e:
            logger.error(f"Error training LSTM: {str(e)}")
            raise

    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                          X_val: Optional[np.ndarray] = None,
                          y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train Random Forest model with hyperparameter tuning
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Dictionary containing model and metrics
        """
        try:
            # Define parameter grid
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10]
            }
            
            # Create model
            model = RandomForestRegressor(random_state=42)
            
            # Use TimeSeriesSplit for cross-validation
            tscv = TimeSeriesSplit(n_splits=3)
            
            # Perform grid search
            grid_search = GridSearchCV(
                model,
                param_grid,
                cv=tscv,
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            
            grid_search.fit(X_train.reshape(X_train.shape[0], -1), y_train)
            best_model = grid_search.best_estimator_
            
            # Calculate metrics
            train_metrics = self._calculate_metrics(best_model, X_train, y_train)
            if X_val is not None and y_val is not None:
                val_metrics = self._calculate_metrics(best_model, X_val, y_val)
            else:
                val_metrics = None
            
            # Log model to MLflow
            model_name = 'random_forest_model'
            model_type = 'rf'
            
            log_model(
                best_model,
                model_type,
                params={
                    'model_type': 'random_forest',
                    'best_params': grid_search.best_params_,
                    'n_features': X_train.shape[2]
                },
                metrics={
                    'train_mse': train_metrics['mse'],
                    'train_r2': train_metrics['r2'],
                    'val_mse': val_metrics['mse'] if val_metrics else None,
                    'val_r2': val_metrics['r2'] if val_metrics else None
                }
            )
            
            return {
                'model': best_model,
                'model_type': model_type,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'best_params': grid_search.best_params_
            }
            
        except Exception as e:
            logger.error(f"Error training Random Forest: {str(e)}")
            raise

    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray,
                     X_val: Optional[np.ndarray] = None,
                     y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train XGBoost model with hyperparameter tuning
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Dictionary containing model and metrics
        """
        try:
            # Define parameter grid
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.3]
            }
            
            # Create model
            model = XGBRegressor(random_state=42)
            
            # Use TimeSeriesSplit for cross-validation
            tscv = TimeSeriesSplit(n_splits=3)
            
            # Perform grid search
            grid_search = GridSearchCV(
                model,
                param_grid,
                cv=tscv,
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            
            grid_search.fit(X_train.reshape(X_train.shape[0], -1), y_train)
            best_model = grid_search.best_estimator_
            
            # Calculate metrics
            train_metrics = self._calculate_metrics(best_model, X_train, y_train)
            if X_val is not None and y_val is not None:
                val_metrics = self._calculate_metrics(best_model, X_val, y_val)
            else:
                val_metrics = None
            
            # Log model to MLflow
            model_name = 'xgboost_model'
            model_type = 'xgboost'
            
            log_model(
                best_model,
                model_type,
                params={
                    'model_type': 'xgboost',
                    'best_params': grid_search.best_params_,
                    'n_features': X_train.shape[2]
                },
                metrics={
                    'train_mse': train_metrics['mse'],
                    'train_r2': train_metrics['r2'],
                    'val_mse': val_metrics['mse'] if val_metrics else None,
                    'val_r2': val_metrics['r2'] if val_metrics else None
                }
            )
            
            return {
                'model': best_model,
                'model_type': model_type,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'best_params': grid_search.best_params_
            }
            
        except Exception as e:
            logger.error(f"Error training XGBoost: {str(e)}")
            raise

    def train_prophet(self, df: pd.DataFrame, 
                     time_col: str = 'Date',
                     value_col: str = 'Close') -> Dict:
        """
        Train Prophet model
        
        Args:
            df: Input DataFrame with time and value columns
            time_col: Column name for time
            value_col: Column name for value
            
        Returns:
            Dictionary containing model and metrics
        """
        try:
            # Prepare data for Prophet
            prophet_df = df[[time_col, value_col]].copy()
            prophet_df.columns = ['ds', 'y']
            
            # Create and train model
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=True
            )
            model.fit(prophet_df)
            
            # Calculate metrics
            train_metrics = self._calculate_metrics_prophet(model, prophet_df)
            
            # Log model to MLflow
            model_name = 'prophet_model'
            model_type = 'prophet'
            
            log_model(
                model,
                model_type,
                params={
                    'model_type': 'prophet',
                    'seasonality': {
                        'yearly': True,
                        'weekly': True,
                        'daily': True
                    }
                },
                metrics={
                    'train_mse': train_metrics['mse'],
                    'train_r2': train_metrics['r2']
                }
            )
            
            return {
                'model': model,
                'model_type': model_type,
                'train_metrics': train_metrics
            }
            
        except Exception as e:
            logger.error(f"Error training Prophet: {str(e)}")
            raise

    def train_ensemble(self, models: Dict[str, Any],
                      X_train: np.ndarray, y_train: np.ndarray,
                      X_val: Optional[np.ndarray] = None,
                      y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train ensemble model using weighted averaging
        
        Args:
            models: Dictionary of trained models
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            
        Returns:
            Dictionary containing ensemble model and metrics
        """
        try:
            # Calculate weights based on validation performance
            weights = self._calculate_weights(models, X_val, y_val)
            
            # Create ensemble model
            ensemble_model = EnsembleModel(models, weights)
            
            # Calculate metrics
            train_metrics = self._calculate_metrics_ensemble(
                ensemble_model,
                models,
                X_train,
                y_train
            )
            if X_val is not None and y_val is not None:
                val_metrics = self._calculate_metrics_ensemble(
                    ensemble_model,
                    models,
                    X_val,
                    y_val
                )
            else:
                val_metrics = None
            
            # Log model to MLflow
            model_name = 'ensemble_model'
            model_type = 'ensemble'
            
            log_model(
                ensemble_model,
                model_type,
                params={
                    'model_type': 'ensemble',
                    'component_models': list(models.keys()),
                    'weights': weights
                },
                metrics={
                    'train_mse': train_metrics['mse'],
                    'train_r2': train_metrics['r2'],
                    'val_mse': val_metrics['mse'] if val_metrics else None,
                    'val_r2': val_metrics['r2'] if val_metrics else None
                }
            )
            
            return {
                'model': ensemble_model,
                'model_type': model_type,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'weights': weights
            }
            
        except Exception as e:
            logger.error(f"Error training Ensemble: {str(e)}")
            raise

    def _calculate_metrics(self, model, X: np.ndarray, y: np.ndarray) -> Dict:
        """Calculate metrics for non-sequence models"""
        y_pred = model.predict(X.reshape(X.shape[0], -1))
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        return {'mse': mse, 'r2': r2}

    def _calculate_metrics_lstm(self, model, X: np.ndarray, y: np.ndarray) -> Dict:
        """Calculate metrics for LSTM models"""
        y_pred = model.predict(X)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        return {'mse': mse, 'r2': r2}

    def _calculate_metrics_prophet(self, model, df: pd.DataFrame) -> Dict:
        """Calculate metrics for Prophet models"""
        forecast = model.predict(df)
        mse = mean_squared_error(df['y'], forecast['yhat'])
        r2 = r2_score(df['y'], forecast['yhat'])
        return {'mse': mse, 'r2': r2}

    def _calculate_metrics_ensemble(self, ensemble_model, models, X: np.ndarray, y: np.ndarray) -> Dict:
        """Calculate metrics for ensemble models"""
        y_pred = ensemble_model.predict(X)
        mse = mean_squared_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        return {'mse': mse, 'r2': r2}

    def _calculate_weights(self, models: Dict[str, Any],
                          X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Calculate weights for ensemble model based on validation performance"""
        if X_val is None or y_val is None:
            return {model_type: 1/len(models) for model_type in models}
            
        scores = {}
        for model_type, model in models.items():
            if model_type == 'lstm':
                score = model.evaluate(X_val, y_val, verbose=0)
            else:
                y_pred = model.predict(X_val.reshape(X_val.shape[0], -1))
                score = mean_squared_error(y_val, y_pred)
            scores[model_type] = score
            
        # Normalize scores to get weights
        total = sum(scores.values())
        return {model_type: score/total for model_type, score in scores.items()}

class EnsembleModel:
    def __init__(self, models: Dict[str, Any], weights: Dict[str, float]):
        """
        Initialize ensemble model
        
        Args:
            models: Dictionary of component models
            weights: Dictionary of model weights
        """
        self.models = models
        self.weights = weights
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using weighted average of component models"""
        predictions = []
        for model_type, model in self.models.items():
            if model_type == 'lstm':
                pred = model.predict(X)
            else:
                pred = model.predict(X.reshape(X.shape[0], -1))
            predictions.append(pred * self.weights[model_type])
            
        return np.sum(predictions, axis=0)
