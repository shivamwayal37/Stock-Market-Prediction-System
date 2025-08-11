from prometheus_client import start_http_server, Counter, Histogram, Gauge
from datetime import datetime
import time
import logging

# Initialize metrics
PREDICTION_COUNTER = Counter(
    'stock_prediction_count',
    'Number of stock predictions made',
    ['model_type', 'prediction_type', 'status']
)

PREDICTION_LATENCY = Histogram(
    'stock_prediction_latency_seconds',
    'Prediction latency in seconds',
    ['model_type']
)

MODEL_ACCURACY = Gauge(
    'stock_prediction_accuracy',
    'Model prediction accuracy',
    ['model_type', 'prediction_type']
)

MODEL_DRIFT = Gauge(
    'stock_prediction_drift',
    'Model drift score',
    ['model_type']
)

class MetricsCollector:
    def __init__(self, port=8080):
        self.port = port
        self.logger = logging.getLogger(__name__)
        self.model_drift_scores = {}
        self.last_drift_check = {}
        
        # Start Prometheus HTTP server
        start_http_server(port)
        self.logger.info(f"Prometheus metrics server started on port {port}")

    def record_prediction(self, model_type, prediction_type, status='success'):
        """Record a prediction event"""
        PREDICTION_COUNTER.labels(
            model_type=model_type,
            prediction_type=prediction_type,
            status=status
        ).inc()

    def record_latency(self, model_type, latency):
        """Record prediction latency"""
        PREDICTION_LATENCY.labels(model_type=model_type).observe(latency)

    def update_accuracy(self, model_type, prediction_type, accuracy):
        """Update model accuracy"""
        MODEL_ACCURACY.labels(
            model_type=model_type,
            prediction_type=prediction_type
        ).set(accuracy)

    def update_drift_score(self, model_type, drift_score):
        """Update model drift score"""
        MODEL_DRIFT.labels(model_type=model_type).set(drift_score)
        self.model_drift_scores[model_type] = drift_score
        self.last_drift_check[model_type] = datetime.now()

    def check_drift(self, model_type, current_drift_score, threshold=0.1):
        """Check for model drift"""
        if model_type not in self.model_drift_scores:
            self.model_drift_scores[model_type] = current_drift_score
            return False

        last_score = self.model_drift_scores[model_type]
        drift_detected = abs(current_drift_score - last_score) > threshold
        
        if drift_detected:
            self.logger.warning(f"Model drift detected for {model_type}: {current_drift_score} (threshold: {threshold})")
            return True
        
        return False

    def get_metrics_summary(self):
        """Get summary of all metrics"""
        return {
            'prediction_count': dict(PREDICTION_COUNTER._value.get()),
            'latency': dict(PREDICTION_LATENCY._buckets),
            'accuracy': dict(MODEL_ACCURACY._value.get()),
            'drift_scores': self.model_drift_scores
        }

    def start_periodic_updates(self, interval=60):
        """Start periodic metric updates"""
        def update_metrics():
            while True:
                time.sleep(interval)
                # Add any periodic metric updates here
                pass

        import threading
        threading.Thread(target=update_metrics, daemon=True).start()
