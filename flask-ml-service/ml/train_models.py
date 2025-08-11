import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os
import logging
import pickle

logger = logging.getLogger(__name__)

def prepare_data(df: pd.DataFrame, symbol: str, prediction_type: str):
    """
    Prepare data for model training
    
    Args:
        df: Input dataframe
        symbol: Stock symbol
        prediction_type: Type of prediction
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    # Filter data for the symbol
    stock_data = df[df['Symbol'] == symbol]
    
    # Select features
    features = ['Open', 'High', 'Low', 'Close', 'Volume',
               'VIX', 'Market_Return', 'News_Sentiment',
               'Social_Sentiment', 'News_Volume', 'Social_Mentions']
    
    # Prepare target variable based on prediction type
    if prediction_type == 'short':
        # Predict next day's close price
        X = stock_data[features].values[:-1]
        y = stock_data['Close'].values[1:]
    elif prediction_type == 'medium':
        # Predict next week's close price
        X = stock_data[features].values[:-5]
        y = stock_data['Close'].values[5:]
    else:  # long
        # Predict next month's close price
        X = stock_data[features].values[:-20]
        y = stock_data['Close'].values[20:]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler

def create_model(input_shape):
    """
    Create a neural network model
    """
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_shape,)),
        Dropout(0.2),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_model(symbol: str, prediction_type: str):
    """
    Train a model for a specific stock and prediction type
    """
    try:
        # Load transformed data
        df = pd.read_csv('datasets/transformed_train.csv')
        
        # Prepare data
        X_train, X_test, y_train, y_test, scaler = prepare_data(df, symbol, prediction_type)
        
        # Create and train model
        model = create_model(X_train.shape[1])
        
        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=100,
            batch_size=32,
            callbacks=[early_stopping]
        )
        
        # Save model
        model_dir = os.path.join('models', symbol)
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, f'{prediction_type}.h5')
        model.save(model_path)
        logger.info(f"Saved model to {model_path}")
        
        # Save scaler
        scaler_path = os.path.join(model_dir, f'{prediction_type}_scaler.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        logger.info(f"Saved scaler to {scaler_path}")
        
        return model
        
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        raise

if __name__ == '__main__':
    # Train models for all stocks and prediction types
    stocks = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'META']
    prediction_types = ['short', 'medium', 'long']
    
    for stock in stocks:
        for pred_type in prediction_types:
            print(f"\nTraining {stock} {pred_type} model...")
            model = train_model(stock, pred_type)
            print(f"Model training complete for {stock} {pred_type}")
