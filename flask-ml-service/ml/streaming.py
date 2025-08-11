from kafka import KafkaProducer
import json
import logging
from datetime import datetime
import time
from typing import Dict, Any

logger = logging.getLogger(__name__)

class StreamingProcessor:
    def __init__(self, bootstrap_servers: str = 'localhost:9092',
                 prediction_topic: str = 'stock_predictions',
                 metrics_topic: str = 'model_metrics'):
        """
        Initialize Kafka producer for streaming predictions
        
        Args:
            bootstrap_servers: Kafka bootstrap servers
            prediction_topic: Topic for predictions
            metrics_topic: Topic for model metrics
        """
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        self.prediction_topic = prediction_topic
        self.metrics_topic = metrics_topic
        self.metrics = {
            'produced_predictions': 0,
            'produced_metrics': 0,
            'failed_productions': 0
        }

    def send_prediction(self, prediction: Dict[str, Any]) -> bool:
        """Send prediction to Kafka topic"""
        try:
            key = {
                'stock_symbol': prediction['stock_symbol'],
                'model_type': prediction['model_type'],
                'timestamp': datetime.now().isoformat()
            }
            
            self.producer.send(
                self.prediction_topic,
                key=key,
                value=prediction
            ).get(timeout=10)
            
            self.metrics['produced_predictions'] += 1
            logger.info(f"Prediction sent to Kafka: {prediction['stock_symbol']}")
            return True
        except Exception as e:
            logger.error(f"Failed to send prediction: {str(e)}")
            self.metrics['failed_productions'] += 1
            return False

    def send_metrics(self, metrics: Dict[str, Any]) -> bool:
        """Send model metrics to Kafka topic"""
        try:
            key = {
                'model_type': metrics['model_type'],
                'timestamp': datetime.now().isoformat()
            }
            
            self.producer.send(
                self.metrics_topic,
                key=key,
                value=metrics
            ).get(timeout=10)
            
            self.metrics['produced_metrics'] += 1
            logger.info(f"Metrics sent to Kafka: {metrics['model_type']}")
            return True
        except Exception as e:
            logger.error(f"Failed to send metrics: {str(e)}")
            self.metrics['failed_productions'] += 1
            return False

    def flush(self):
        """Flush all pending messages"""
        self.producer.flush()
        logger.info("Flushed all pending messages")

    def close(self):
        """Close Kafka producer"""
        self.producer.close()
        logger.info("Closed Kafka producer")

    def get_stats(self) -> Dict:
        """Get streaming statistics"""
        return {
            'produced_predictions': self.metrics['produced_predictions'],
            'produced_metrics': self.metrics['produced_metrics'],
            'failed_productions': self.metrics['failed_productions'],
            'success_rate': (self.metrics['produced_predictions'] + 
                           self.metrics['produced_metrics']) / 
                           (self.metrics['failed_productions'] + 1) if 
                           self.metrics['failed_productions'] > 0 else 1.0
        }

    def start_consumer(self, topic: str, group_id: str = 'stock_prediction_consumer'):
        """Start Kafka consumer for testing"""
        from kafka import KafkaConsumer
        
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=self.bootstrap_servers,
            group_id=group_id,
            value_deserializer=lambda x: json.loads(x.decode('utf-8'))
        )
        
        for message in consumer:
            logger.info(f"Received message: {message.value}")
            # Process message here
            
    def create_topics(self):
        """Create necessary Kafka topics"""
        from kafka.admin import KafkaAdminClient, NewTopic
        
        admin_client = KafkaAdminClient(bootstrap_servers=self.bootstrap_servers)
        
        topics = [
            NewTopic(name=self.prediction_topic, num_partitions=3, replication_factor=1),
            NewTopic(name=self.metrics_topic, num_partitions=1, replication_factor=1)
        ]
        
        try:
            admin_client.create_topics(new_topics=topics, validate_only=False)
            logger.info(f"Created topics: {self.prediction_topic}, {self.metrics_topic}")
        except Exception as e:
            logger.error(f"Failed to create topics: {str(e)}")

    def monitor_topics(self, interval: int = 60):
        """Monitor Kafka topics for health"""
        from kafka import TopicPartition
        
        consumer = KafkaConsumer(
            bootstrap_servers=self.bootstrap_servers,
            consumer_timeout_ms=1000
        )
        
        def check_topics():
            while True:
                try:
                    topics = consumer.topics()
                    logger.info(f"Active topics: {topics}")
                    time.sleep(interval)
                except Exception as e:
                    logger.error(f"Topic monitoring error: {str(e)}")
                    time.sleep(interval)

        import threading
        threading.Thread(target=check_topics, daemon=True).start()
