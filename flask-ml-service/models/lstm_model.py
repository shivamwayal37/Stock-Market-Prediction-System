import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from technical_indicators import TechnicalIndicators
import tensorflow as tf

class LSTMModel:
    def __init__(self):
        self.indicators = TechnicalIndicators()
        self.model = None
        self.scalers = {}
        self.sequence_length = 60
        self.batch_size = 32
        self.epochs = 50
        self.patience = 5

    def prepare_data(self, data, sequence_length=None):
        """
        Prepare data with technical indicators and create sequences
        """
        if sequence_length is None:
            sequence_length = self.sequence_length

        # Add technical indicators
        df = self.indicators.add_technical_indicators(data)
        
        # Drop NaN values
        df = df.dropna()
        
        # Create scalers for each feature
        for col in df.columns:
            scaler = MinMaxScaler(feature_range=(0, 1))
            self.scalers[col] = scaler
            df[col] = scaler.fit_transform(df[col].values.reshape(-1, 1))

        # Create sequences
        X, y = [], []
        for i in range(sequence_length, len(df)):
            X.append(df.iloc[i-sequence_length:i].values)
            y.append(df['Close'].iloc[i])

        return np.array(X), np.array(y)

    def build_model(self, input_shape):
        """
        Build LSTM model with improved architecture
        """
        model = Sequential([
            Bidirectional(
                LSTM(128, return_sequences=True),
                input_shape=input_shape
            ),
            Dropout(0.3),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.3),
            Bidirectional(LSTM(32)),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(1)
        ])

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mean_squared_error',
            metrics=['mae']
        )

        return model

    def train(self, data, validation_split=0.2):
        """
        Train the LSTM model with technical indicators
        """
        # Prepare data
        X, y = self.prepare_data(data)
        
        # Split data
        split_idx = int(len(X) * (1 - validation_split))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        # Build model
        self.model = self.build_model(X_train.shape[1:])

        # Define callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=self.patience,
            restore_best_weights=True
        )

        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stopping],
            verbose=1
        )

        # Print training results
        print("\nTraining completed!")
        print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
        print(f"Final validation MAE: {history.history['val_mae'][-1]:.4f}")

        return history

    def predict(self, data, days_ahead=1):
        """
        Make predictions using the trained model
        """
        if self.model is None:
            raise ValueError("Model not trained. Please call train() first.")

        # Prepare data for prediction
        X, _ = self.prepare_data(data, sequence_length=self.sequence_length)
        
        # Make predictions
        predictions = self.model.predict(X[-days_ahead:], batch_size=self.batch_size)
        
        # Inverse transform predictions
        predicted_price = self.scalers['Close'].inverse_transform(predictions)
        
        # Get the last prediction
        last_date = data.index[-1]
        
        return [{
            "date": str(last_date + pd.DateOffset(days=days_ahead)),
            "predictedPrice": float(predicted_price[0][0]),
            "confidence": float(self.model.evaluate(X[-days_ahead:], predictions, verbose=0)[1])
        }]

    def evaluate(self, data):
        """
        Evaluate model performance on test data
        """
        if self.model is None:
            raise ValueError("Model not trained. Please call train() first.")

        # Prepare test data
        X, y = self.prepare_data(data)
        
        # Evaluate model
        loss, mae = self.model.evaluate(X, y, verbose=0)
        
        return {
            "loss": float(loss),
            "mae": float(mae),
            "r2": float(1 - (loss / np.var(y)))
        }