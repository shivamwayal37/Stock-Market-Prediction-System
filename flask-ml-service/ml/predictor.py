import numpy as np
import pandas as pd
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class StockPredictor:
    def __init__(self, model):
        """
        Initialize the stock predictor
        
        Args:
            model: Trained prediction model
        """
        self.model = model
        self.features = ['Open', 'High', 'Low', 'Close', 'Volume',
                        'VIX', 'Market_Return', 'News_Sentiment',
                        'Social_Sentiment', 'News_Volume', 'Social_Mentions']
        
    def predict(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Make predictions using the model
        
        Args:
            data: Input data for prediction
            
        Returns:
            Dictionary containing prediction results
        """
        try:
            # Prepare input features
            X = data[self.features].values
            
            # Make prediction
            prediction = self.model.predict(X)
            
            # Format results
            results = {
                'predicted_price': float(prediction[0]),
                'confidence_score': self._calculate_confidence(X),
                'features_used': self.features
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise
            
    def _calculate_confidence(self, X: np.ndarray) -> float:
        """
        Calculate prediction confidence score
        
        Args:
            X: Input features
            
        Returns:
            Confidence score between 0 and 1
        """
        # Simple confidence calculation based on feature consistency
        volatility = np.std(X[:, :4])  # Std deviation of OHLC
        volume_change = np.abs(np.diff(X[:, 4]) / X[:, 4]).mean()
        
        # Higher volatility and volume change lead to lower confidence
        confidence = max(0.5, 1 - (volatility + volume_change) / 2)
        return float(confidence)
