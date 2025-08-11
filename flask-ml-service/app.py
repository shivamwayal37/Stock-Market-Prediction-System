from flask import Flask, request, jsonify
from flask_cors import CORS
from data.data_transformer import DataTransformer
from ml.prediction_endpoints import prediction_bp
import logging

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Register blueprints
app.register_blueprint(prediction_bp)

@app.route('/')
def home():
    return jsonify({'status': 'Stock Market Prediction Service'})

@app.before_request
def log_request_info():
    logger.info(f"Incoming request: {request.method} {request.url}")

@app.after_request
def log_response_info(response):
    logger.info(f"Response status: {response.status_code}")
    return response

@app.errorhandler(Exception)
def handle_exception(e):
    logger.error(f"An error occurred: {str(e)}")
    return jsonify({"error": "An internal error occurred"}), 500

@app.route('/predict', methods=['GET'])
def predict():
    symbol = request.args.get('symbol')
    if not symbol:
        return jsonify({"error": "Symbol is required"}), 400

    predictions = get_combined_predictions(symbol)
    return jsonify(predictions)

if __name__ == '__main__':
    app.run(debug=True)