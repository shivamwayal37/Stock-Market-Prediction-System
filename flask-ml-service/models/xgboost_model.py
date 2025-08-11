import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
from technical_indicators import TechnicalIndicators

class XGBoostModel:
    def __init__(self):
        self.indicators = TechnicalIndicators()
        self.model = None
        self.best_params = None

    def train(self, data, cv=5):
        """
        Train XGBoost model with technical indicators and hyperparameter tuning
        """
        # Prepare features with technical indicators
        X, y = self.indicators.prepare_features(data)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Define parameter grid for GridSearch
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }

        # Initialize XGBoost model
        xgb = XGBRegressor(random_state=42)

        # Perform GridSearchCV
        grid_search = GridSearchCV(
            estimator=xgb,
            param_grid=param_grid,
            cv=cv,
            scoring='neg_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )

        # Fit the model
        grid_search.fit(X_train, y_train)
        
        # Get best parameters and model
        self.best_params = grid_search.best_params_
        self.model = grid_search.best_estimator_

        # Evaluate model
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"Best Parameters: {self.best_params}")
        print(f"Train Score: {train_score:.4f}")
        print(f"Test Score: {test_score:.4f}")

    def predict(self, data, days_ahead=1):
        """
        Make predictions using the trained model
        """
        if self.model is None:
            raise ValueError("Model not trained. Please call train() first.")

        # Prepare features for prediction
        X = self.indicators.prepare_features(data)
        
        # Make predictions
        predictions = self.model.predict(X)
        
        # Get the last prediction
        last_date = data.index[-1]
        last_prediction = predictions[-1]
        
        return [{
            "date": str(last_date + pd.DateOffset(days=days_ahead)),
            "predictedPrice": float(last_prediction),
            "confidence": float(self.model.score(X, data['Target']))
        }]

    def get_feature_importance(self):
        """
        Get feature importance from the trained model
        """
        if self.model is None:
            raise ValueError("Model not trained. Please call train() first.")

        importance = pd.DataFrame({
            'feature': self.model.get_booster().feature_names,
            'importance': self.model.feature_importances_
        })
        return importance.sort_values('importance', ascending=False)