from kafka import KafkaConsumer
import json
import logging
from datetime import datetime
from metrics import MetricsCollector
from cache import Cache
import threading
import time

logger = logging.getLogger(__name__)

class PredictionConsumer:
    def __init__(self, bootstrap_servers='localhost:9092',
                 prediction_topic='stock_predictions',
                 metrics_topic='model_metrics',
                 group_id='stock_prediction_consumer'):
        """
        Initialize Kafka consumer for predictions
        
        Args:
            bootstrap_servers: Kafka bootstrap servers
            prediction_topic: Topic for predictions
            metrics_topic: Topic for model metrics
            group_id: Consumer group ID
        """
        self.consumer = KafkaConsumer(
            prediction_topic,
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            value_deserializer=lambda x: json.loads(x.decode('utf-8')),
            auto_offset_reset='latest'
        )
        
        self.metrics = MetricsCollector()
        self.cache = Cache()
        self.metrics_topic = metrics_topic
        self.bootstrap_servers = bootstrap_servers
        
        # Start metrics collection thread
        self._start_metrics_collection()

    def _start_metrics_collection(self):
        """Start periodic metrics collection"""
        def collect_metrics():
            while True:
                try:
                    metrics = self.cache.get_metrics()
                    self._send_metrics(metrics)
                    time.sleep(60)  # Collect every minute
                except Exception as e:
                    logger.error(f"Metrics collection error: {str(e)}")
                    time.sleep(60)

        thread = threading.Thread(target=collect_metrics, daemon=True)
        thread.start()

    def _send_metrics(self, metrics):
        """Send metrics to Kafka"""
        producer = KafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        
        try:
            producer.send(
                self.metrics_topic,
                key={'timestamp': datetime.now().isoformat()},
                value=metrics
            ).get(timeout=10)
            logger.info("Metrics sent to Kafka")
        except Exception as e:
            logger.error(f"Failed to send metrics: {str(e)}")
        finally:
            producer.close()

    def process_prediction(self, prediction):
        """Process incoming prediction"""
        try:
            # Record prediction metrics
            self.metrics.record_prediction(
                prediction['model_type'],
                prediction['prediction_type'],
                prediction.get('status', 'success')
            )
            
            # Cache the prediction
            self.cache.cache_prediction(
                prediction['model_type'],
                prediction['stock_symbol'],
                prediction['prediction_type'],
                prediction,
                ttl=3600  # Cache for 1 hour
            )
            
            # Check for model drift
            if 'actual_price' in prediction:
                drift_score = self._calculate_drift_score(
                    prediction['predicted_price'],
                    prediction['actual_price']
                )
                self.metrics.update_drift_score(
                    prediction['model_type'],
                    drift_score
                )
                
                # Check if drift threshold is exceeded
                if self.metrics.check_drift(prediction['model_type'], drift_score, threshold=0.1):
                    logger.warning(f"Model drift detected for {prediction['model_type']}")
                    # TODO: Trigger model retraining
                    
            return True
        except Exception as e:
            logger.error(f"Prediction processing error: {str(e)}")
            return False

    def _calculate_drift_score(self, predicted, actual):
        """Calculate model drift score"""
        if actual == 0:
            return 0
            
        error = abs(predicted - actual) / actual
        return error

    def start(self):
        """Start consuming predictions"""
        logger.info("Starting prediction consumer...")
        for message in self.consumer:
            try:
                prediction = message.value
                logger.info(f"Received prediction: {prediction['stock_symbol']}")
                self.process_prediction(prediction)
            except Exception as e:
                logger.error(f"Error processing message: {str(e)}")

    def close(self):
        """Close consumer"""
        logger.info("Closing prediction consumer...")
        self.consumer.close()

    def get_stats(self):
        """Get consumer statistics"""
        return {
            'cache_metrics': self.cache.get_metrics(),
            'metrics_collected': self.metrics.get_metrics_summary(),
            'consumer_group': self.consumer.config['group_id']
        }
