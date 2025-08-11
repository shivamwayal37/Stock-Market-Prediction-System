import os
import json
from typing import Dict, Any
import logging
import tensorflow as tf

logger = logging.getLogger(__name__)

def load_model(symbol: str, prediction_type: str) -> tf.keras.Model:
    """
    Load the appropriate prediction model
    
    Args:
        symbol: Stock symbol (AAPL, GOOGL, etc.)
        prediction_type: Type of prediction (short, medium, long)
        
    Returns:
        Loaded TensorFlow model
    """
    try:
        # Define model paths
        model_dir = os.path.join('models', symbol)
        model_path = os.path.join(model_dir, f'{prediction_type}.h5')
        
        # Create model directory if it doesn't exist
        os.makedirs(model_dir, exist_ok=True)
        
        # Check if model exists
        if not os.path.exists(model_path):
            logger.warning(f"Model not found at {model_path}. Using default model.")
            # Create a simple default model
            model = create_default_model()
        else:
            # Load existing model
            model = tf.keras.models.load_model(model_path)
            logger.info(f"Loaded model from {model_path}")
        
        return model
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

def create_default_model() -> tf.keras.Model:
    """
    Create a default prediction model
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(11,)),  # 11 features
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1)  # Predicted price
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse'
    )
    
    return model

def save_model(model: tf.keras.Model, symbol: str, prediction_type: str) -> None:
    """
    Save a trained model
    
    Args:
        model: Trained TensorFlow model
        symbol: Stock symbol
        prediction_type: Type of prediction
    """
    try:
        model_dir = os.path.join('models', symbol)
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, f'{prediction_type}.h5')
        model.save(model_path)
        logger.info(f"Saved model to {model_path}")
        
    except Exception as e:
        logger.error(f"Error saving model: {str(e)}")
        raise
