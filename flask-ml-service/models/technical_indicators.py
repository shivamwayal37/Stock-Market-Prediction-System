import pandas as pd
import numpy as np
from ta import add_all_ta_features
from ta.utils import dropna

class TechnicalIndicators:
    def __init__(self):
        pass

    def add_technical_indicators(self, df):
        """
        Add various technical indicators to the dataframe
        """
        # Ensure proper datetime index
        df = dropna(df)
        
        # Add all technical indicators using ta library
        df = add_all_ta_features(
            df,
            open="Open",
            high="High",
            low="Low",
            close="Close",
            volume="Volume"
        )
        
        # Add additional custom indicators
        df = self._add_custom_indicators(df)
        
        return df

    def _add_custom_indicators(self, df):
        """
        Add custom technical indicators
        """
        # Moving Averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['SMA_200'] = df['Close'].rolling(window=200).mean()
        
        # Exponential Moving Averages
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
        df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
        df['EMA_200'] = df['Close'].ewm(span=200, adjust=False).mean()
        
        # Bollinger Bands
        df['BB_MA'] = df['Close'].rolling(window=20).mean()
        df['BB_STD'] = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_MA'] + (df['BB_STD'] * 2)
        df['BB_Lower'] = df['BB_MA'] - (df['BB_STD'] * 2)
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Volume indicators
        df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
        
        return df

    def get_indicator_features(self, df):
        """
        Get only the indicator features for model training
        """
        # List of indicator columns to keep
        indicator_cols = [
            'SMA_20', 'SMA_50', 'SMA_200',
            'EMA_20', 'EMA_50', 'EMA_200',
            'BB_MA', 'BB_STD', 'BB_Upper', 'BB_Lower',
            'RSI', 'MACD', 'MACD_Signal',
            'OBV',
            # Add other indicator columns as needed
        ]
        
        # Add ta library indicators
        indicator_cols.extend([
            'momentum_rsi', 'trend_macd', 'trend_macd_signal',
            'volatility_bbw', 'volatility_bbh', 'volatility_bbl',
            'volume_obv', 'volume_cmf', 'volume_vpt',
            # Add other ta library indicators as needed
        ])
        
        return df[indicator_cols]

    def prepare_features(self, df, target_col='Close', days_ahead=1):
        """
        Prepare features and target for model training
        """
        # Add technical indicators
        df = self.add_technical_indicators(df)
        
        # Create target variable
        df['Target'] = df[target_col].shift(-days_ahead)
        
        # Drop rows with NaN values
        df = df.dropna()
        
        # Get features and target
        X = self.get_indicator_features(df)
        y = df['Target']
        
        return X, y
