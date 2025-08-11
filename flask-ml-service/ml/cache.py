import redis
import json
import time
from datetime import datetime, timedelta
from typing import Any, Optional, Dict
import logging

logger = logging.getLogger(__name__)

class Cache:
    def __init__(self, host: str = 'localhost', port: int = 6379, db: int = 0, ttl: int = 3600):
        """
        Initialize Redis cache
        
        Args:
            host: Redis server host
            port: Redis server port
            db: Redis database number
            ttl: Default time-to-live in seconds
        """
        self.client = redis.Redis(host=host, port=port, db=db)
        self.ttl = ttl
        self.metrics = {
            'hits': 0,
            'misses': 0,
            'evictions': 0
        }

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        value = self.client.get(key)
        if value is not None:
            self.metrics['hits'] += 1
            return json.loads(value)
        self.metrics['misses'] += 1
        return None

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value in cache with optional TTL"""
        try:
            value_str = json.dumps(value)
            self.client.set(key, value_str, ex=ttl or self.ttl)
            return True
        except Exception as e:
            logger.error(f"Cache set error: {str(e)}")
            return False

    def delete(self, key: str) -> bool:
        """Delete value from cache"""
        return self.client.delete(key) > 0

    def clear(self, pattern: str = '*'):
        """Clear cache entries matching pattern"""
        keys = self.client.keys(pattern)
        if keys:
            self.client.delete(*keys)
            self.metrics['evictions'] += len(keys)

    def get_metrics(self) -> Dict:
        """Get cache metrics"""
        return {
            'hits': self.metrics['hits'],
            'misses': self.metrics['misses'],
            'evictions': self.metrics['evictions'],
            'hit_rate': self.metrics['hits'] / (self.metrics['hits'] + self.metrics['misses']) if (self.metrics['hits'] + self.metrics['misses']) > 0 else 0
        }

    def get_model_cache_key(self, model_type: str, stock_symbol: str, prediction_type: str) -> str:
        """Generate cache key for model predictions"""
        return f"model:{model_type}:stock:{stock_symbol}:type:{prediction_type}"

    def get_feature_cache_key(self, stock_symbol: str, feature_type: str) -> str:
        """Generate cache key for features"""
        return f"feature:{stock_symbol}:{feature_type}"

    def cache_prediction(self, model_type: str, stock_symbol: str, prediction_type: str, prediction: Any, ttl: Optional[int] = None) -> bool:
        """Cache a model prediction"""
        key = self.get_model_cache_key(model_type, stock_symbol, prediction_type)
        return self.set(key, prediction, ttl)

    def get_cached_prediction(self, model_type: str, stock_symbol: str, prediction_type: str) -> Optional[Any]:
        """Get cached model prediction"""
        key = self.get_model_cache_key(model_type, stock_symbol, prediction_type)
        return self.get(key)

    def cache_features(self, stock_symbol: str, feature_type: str, features: Any, ttl: Optional[int] = None) -> bool:
        """Cache extracted features"""
        key = self.get_feature_cache_key(stock_symbol, feature_type)
        return self.set(key, features, ttl)

    def get_cached_features(self, stock_symbol: str, feature_type: str) -> Optional[Any]:
        """Get cached features"""
        key = self.get_feature_cache_key(stock_symbol, feature_type)
        return self.get(key)

    def invalidate_model_cache(self, model_type: str):
        """Invalidate cache for all predictions of a model type"""
        pattern = f"model:{model_type}:*"
        self.clear(pattern)

    def invalidate_stock_cache(self, stock_symbol: str):
        """Invalidate cache for all predictions of a stock"""
        pattern = f"*stock:{stock_symbol}:*"
        self.clear(pattern)

    def invalidate_all(self):
        """Invalidate all cache entries"""
        self.clear('*')

    def get_cache_size(self) -> int:
        """Get current cache size in bytes"""
        return self.client.info()['used_memory']

    def get_cache_usage(self) -> Dict:
        """Get detailed cache usage statistics"""
        info = self.client.info()
        return {
            'size_bytes': info['used_memory'],
            'size_human': info['used_memory_human'],
            'keys': info['db0']['keys'],
            'memory_usage': info['used_memory_peak_human']
        }
