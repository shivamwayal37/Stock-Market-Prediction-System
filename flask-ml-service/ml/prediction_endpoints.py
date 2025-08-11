from flask import Blueprint, request, jsonify
from ml.models import load_model
from ml.predictor import StockPredictor
from data.data_transformer import DataTransformer
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

prediction_bp = Blueprint('prediction', __name__)

@prediction_bp.route('/api/predict', methods=['POST'])
def predict():
    """
    Make stock price predictions
    
    Request body:
    {
        "symbol": "AAPL",
        "prediction_type": "short",  # short, medium, long
        "date": "2025-06-09"
    }
    """
    try:
        data = request.json
        symbol = data.get('symbol')
        prediction_type = data.get('prediction_type', 'short')
        date = data.get('date')

        if not symbol:
            return jsonify({'error': 'Symbol is required'}), 400

        # Load the appropriate model
        model = load_model(symbol, prediction_type)
        
        # Get latest data for prediction
        transformer = DataTransformer(
            input_file='datasets/transformed_train.csv',
            output_file='datasets/temp_prediction.csv'
        )
        
        # Get latest data for the symbol
        df = transformer.transform_data()
        latest_data = df[df['Symbol'] == symbol].tail(1)
        
        # Make prediction
        predictor = StockPredictor(model)
        prediction = predictor.predict(latest_data)
        
        return jsonify({
            'symbol': symbol,
            'date': date,
            'prediction_type': prediction_type,
            'prediction': prediction
        })

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@prediction_bp.route('/api/models', methods=['GET'])
def get_models():
    """
    Get available prediction models
    """
    try:
        models = {}
        for symbol in ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'META']:
            models[symbol] = {
                'short': f'models/{symbol}_short.h5',
                'medium': f'models/{symbol}_medium.h5',
                'long': f'models/{symbol}_long.h5'
            }
        
        return jsonify({'models': models})

    except Exception as e:
        logger.error(f"Models error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@prediction_bp.route('/api/health', methods=['GET'])
def health_check():
    """
    Check service health
    """
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })
