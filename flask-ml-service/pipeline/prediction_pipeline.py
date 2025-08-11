import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import logging
from datetime import datetime
import os
from data_processor import DataProcessor
from feature_engineering import FeatureEngineer
from data_validator import DataValidator
from model_trainer import ModelTrainer
from mlflow_config import log_model, get_model_uri
from model_versioning import ModelVersioning
import mlflow
import json

logger = logging.getLogger(__name__)

class PredictionPipeline:
    def __init__(self, 
                 pipeline_config: Dict = None,
                 pipeline_dir: str = 'pipelines'):
        """
        Initialize prediction pipeline
        
        Args:
            pipeline_config: Pipeline configuration dictionary
            pipeline_dir: Directory to store pipeline artifacts
        """
        self.pipeline_dir = pipeline_dir
        os.makedirs(pipeline_dir, exist_ok=True)
        
        # Initialize components
        self.data_processor = DataProcessor()
        self.feature_engineer = FeatureEngineer()
        self.data_validator = DataValidator()
        self.model_trainer = ModelTrainer()
        self.model_versioning = ModelVersioning()
        
        # Load or set default configuration
        if pipeline_config is None:
            self.pipeline_config = self._load_default_config()
        else:
            self.pipeline_config = pipeline_config
        
    def _load_default_config(self) -> Dict:
        """Load default pipeline configuration"""
        return {
            'data_processing': {
                'window_size': 30,
                'test_size': 0.2
            },
            'feature_engineering': {
                'base_set': 'standard',
                'selected_features': []
            },
            'model_training': {
                'models': ['linear', 'lstm', 'rf', 'xgboost', 'prophet', 'ensemble'],
                'hyperparameters': {
                    'rf': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [None, 10, 20, 30],
                        'min_samples_split': [2, 5, 10]
                    },
                    'xgboost': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 5, 7],
                        'learning_rate': [0.01, 0.1, 0.3]
                    }
                }
            },
            'validation': {
                'max_missing_percentage': 0.1,
                'max_duplicates': 0,
                'outlier_rules': {
                    'Open': {'iqr_multiplier': 1.5, 'max_outliers': 0.05},
                    'High': {'iqr_multiplier': 1.5, 'max_outliers': 0.05},
                    'Low': {'iqr_multiplier': 1.5, 'max_outliers': 0.05},
                    'Close': {'iqr_multiplier': 1.5, 'max_outliers': 0.05},
                    'Volume': {'iqr_multiplier': 3.0, 'max_outliers': 0.1}
                }
            }
        }

    def run_pipeline(self, df: pd.DataFrame, 
                    symbol: str, 
                    pipeline_name: str = 'default') -> Dict:
        """
        Run the complete prediction pipeline
        
        Args:
            df: Input DataFrame
            symbol: Stock symbol
            pipeline_name: Name of the pipeline run
            
        Returns:
            Dictionary containing pipeline results
        """
        try:
            pipeline_results = {
                'pipeline_name': pipeline_name,
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'steps': {}
            }
            
            # Step 1: Data Validation
            logger.info("Starting data validation...")
            validation_results = self.data_validator.validate_data(df, 
                                   self.pipeline_config['validation'])
            pipeline_results['steps']['validation'] = validation_results
            
            if not validation_results['passed']:
                raise ValueError("Data validation failed. Check validation results.")
            
            # Step 2: Feature Engineering
            logger.info("Starting feature engineering...")
            features_df = self.feature_engineer.create_features(
                df,
                self.pipeline_config['feature_engineering']['base_set']
            )
            
            # Select features based on configuration
            if self.pipeline_config['feature_engineering']['selected_features']:
                features_df = features_df[self.pipeline_config['feature_engineering']['selected_features']]
            
            # Validate features
            feature_validation = self.data_validator.validate_features(
                features_df,
                self.pipeline_config['feature_engineering']
            )
            pipeline_results['steps']['feature_engineering'] = {
                'features': list(features_df.columns),
                'validation': feature_validation
            }
            
            # Step 3: Data Processing
            logger.info("Starting data processing...")
            processed_data = self.data_processor.preprocess_data(
                features_df,
                features=features_df.columns.tolist(),
                target='Close',
                window_size=self.pipeline_config['data_processing']['window_size'],
                test_size=self.pipeline_config['data_processing']['test_size']
            )
            
            pipeline_results['steps']['data_processing'] = {
                'window_size': processed_data['X_train'].shape[1],
                'feature_count': processed_data['X_train'].shape[2],
                'train_size': len(processed_data['y_train']),
                'test_size': len(processed_data['y_test'])
            }
            
            # Step 4: Model Training
            logger.info("Starting model training...")
            models = {}
            
            # Train individual models
            for model_type in self.pipeline_config['model_training']['models']:
                if model_type == 'ensemble':
                    continue  # Will be trained later
                    
                logger.info(f"Training {model_type} model...")
                
                if model_type == 'linear':
                    model_results = self.model_trainer.train_linear_regression(
                        processed_data['X_train'],
                        processed_data['y_train'],
                        processed_data['X_test'],
                        processed_data['y_test']
                    )
                elif model_type == 'lstm':
                    model_results = self.model_trainer.train_lstm(
                        processed_data['X_train'],
                        processed_data['y_train'],
                        processed_data['X_test'],
                        processed_data['y_test']
                    )
                elif model_type == 'rf':
                    model_results = self.model_trainer.train_random_forest(
                        processed_data['X_train'],
                        processed_data['y_train'],
                        processed_data['X_test'],
                        processed_data['y_test']
                    )
                elif model_type == 'xgboost':
                    model_results = self.model_trainer.train_xgboost(
                        processed_data['X_train'],
                        processed_data['y_train'],
                        processed_data['X_test'],
                        processed_data['y_test']
                    )
                elif model_type == 'prophet':
                    model_results = self.model_trainer.train_prophet(
                        features_df[['Date', 'Close']].copy()
                    )
                
                models[model_type] = model_results['model']
                pipeline_results['steps'][f'model_{model_type}'] = {
                    'metrics': model_results['train_metrics'],
                    'val_metrics': model_results.get('val_metrics')
                }
            
            # Train ensemble model
            if 'ensemble' in self.pipeline_config['model_training']['models']:
                logger.info("Training ensemble model...")
                ensemble_results = self.model_trainer.train_ensemble(
                    models,
                    processed_data['X_train'],
                    processed_data['y_train'],
                    processed_data['X_test'],
                    processed_data['y_test']
                )
                
                models['ensemble'] = ensemble_results['model']
                pipeline_results['steps']['model_ensemble'] = {
                    'metrics': ensemble_results['train_metrics'],
                    'val_metrics': ensemble_results.get('val_metrics'),
                    'weights': ensemble_results['weights']
                }
            
            # Step 5: Model Versioning
            logger.info("Starting model versioning...")
            for model_type, model in models.items():
                version_info = self.model_versioning.promote_model(
                    model_type,
                    model,
                    pipeline_results['steps'][f'model_{model_type}']['metrics']
                )
                pipeline_results['steps'][f'model_{model_type}']['version'] = version_info
            
            # Save pipeline results
            self._save_pipeline_results(pipeline_results, pipeline_name)
            
            return pipeline_results
            
        except Exception as e:
            logger.error(f"Error in pipeline execution: {str(e)}")
            raise

    def _save_pipeline_results(self, results: Dict, 
                             pipeline_name: str) -> None:
        """
        Save pipeline results to file
        
        Args:
            results: Dictionary containing pipeline results
            pipeline_name: Name of the pipeline run
        """
        try:
            results_dir = os.path.join(self.pipeline_dir, pipeline_name)
            os.makedirs(results_dir, exist_ok=True)
            
            # Save results as JSON
            results_file = os.path.join(results_dir, 'pipeline_results.json')
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=4, default=str)
            
            # Save model artifacts
            for model_type in results['steps']:
                if model_type.startswith('model_'):
                    model_dir = os.path.join(results_dir, model_type)
                    os.makedirs(model_dir, exist_ok=True)
                    
                    # Save model-specific artifacts
                    if model_type == 'model_lstm':
                        # Save LSTM model architecture
                        model_file = os.path.join(model_dir, 'model_architecture.json')
                        with open(model_file, 'w') as f:
                            f.write(results['steps'][model_type]['model'].to_json())
                    
                    # Save feature list
                    features_file = os.path.join(model_dir, 'features.txt')
                    with open(features_file, 'w') as f:
                        f.write('\n'.join(results['steps']['feature_engineering']['features']))
            
        except Exception as e:
            logger.error(f"Error saving pipeline results: {str(e)}")
            raise

    def evaluate_pipeline(self, pipeline_results: Dict) -> Dict:
        """
        Evaluate pipeline performance
        
        Args:
            pipeline_results: Dictionary containing pipeline results
            
        Returns:
            Dictionary containing evaluation metrics
        """
        try:
            evaluation = {
                'data_quality': {},
                'model_performance': {},
                'feature_importance': {},
                'best_model': None
            }
            
            # Evaluate data quality
            validation_results = pipeline_results['steps']['validation']
            evaluation['data_quality'] = {
                'missing_values': validation_results['stats']['missing_values'],
                'outliers': validation_results['stats']['outliers'],
                'warnings': validation_results['warnings']
            }
            
            # Evaluate model performance
            for model_type in pipeline_results['steps']:
                if model_type.startswith('model_'):
                    metrics = pipeline_results['steps'][model_type]['metrics']
                    evaluation['model_performance'][model_type] = {
                        'mse': metrics['mse'],
                        'r2': metrics['r2']
                    }
            
            # Determine best model
            best_model = None
            best_score = float('-inf')
            for model_type, metrics in evaluation['model_performance'].items():
                score = metrics['r2'] - metrics['mse']
                if score > best_score:
                    best_score = score
                    best_model = model_type
            
            evaluation['best_model'] = {
                'model_type': best_model,
                'score': best_score
            }
            
            return evaluation
            
        except Exception as e:
            logger.error(f"Error evaluating pipeline: {str(e)}")
            raise

    def run_batch_prediction(self, df: pd.DataFrame, 
                           symbol: str, 
                           pipeline_name: str = 'default') -> pd.DataFrame:
        """
        Run batch prediction using the best model from pipeline
        
        Args:
            df: Input DataFrame for prediction
            symbol: Stock symbol
            pipeline_name: Name of the pipeline run
            
        Returns:
            DataFrame containing predictions
        """
        try:
            # Load pipeline results
            results_dir = os.path.join(self.pipeline_dir, pipeline_name)
            results_file = os.path.join(results_dir, 'pipeline_results.json')
            with open(results_file, 'r') as f:
                pipeline_results = json.load(f)
            
            # Get best model
            best_model_type = pipeline_results['best_model']['model_type']
            
            # Process input data
            features_df = self.feature_engineer.create_features(
                df,
                self.pipeline_config['feature_engineering']['base_set']
            )
            
            # Load model
            model = self.model_versioning.load_model(
                best_model_type,
                pipeline_results['steps'][best_model_type]['version']
            )
            
            # Make predictions
            if best_model_type == 'lstm':
                predictions = model.predict(
                    features_df.values.reshape(
                        1, 
                        features_df.shape[0],
                        features_df.shape[1]
                    )
                )
            else:
                predictions = model.predict(features_df.values)
            
            # Create prediction DataFrame
            predictions_df = pd.DataFrame({
                'Date': df.index,
                'Symbol': symbol,
                'Predicted_Price': predictions.flatten(),
                'Model_Type': best_model_type
            })
            
            return predictions_df
            
        except Exception as e:
            logger.error(f"Error running batch prediction: {str(e)}")
            raise

    def run_real_time_prediction(self, df: pd.DataFrame, 
                               symbol: str, 
                               pipeline_name: str = 'default') -> Dict:
        """
        Run real-time prediction using the best model from pipeline
        
        Args:
            df: Input DataFrame for prediction (single row)
            symbol: Stock symbol
            pipeline_name: Name of the pipeline run
            
        Returns:
            Dictionary containing prediction results
        """
        try:
            # Load pipeline results
            results_dir = os.path.join(self.pipeline_dir, pipeline_name)
            results_file = os.path.join(results_dir, 'pipeline_results.json')
            with open(results_file, 'r') as f:
                pipeline_results = json.load(f)
            
            # Get best model
            best_model_type = pipeline_results['best_model']['model_type']
            
            # Process input data
            features_df = self.feature_engineer.create_features(
                df,
                self.pipeline_config['feature_engineering']['base_set']
            )
            
            # Load model
            model = self.model_versioning.load_model(
                best_model_type,
                pipeline_results['steps'][best_model_type]['version']
            )
            
            # Make prediction
            if best_model_type == 'lstm':
                prediction = model.predict(
                    features_df.values.reshape(
                        1, 
                        features_df.shape[0],
                        features_df.shape[1]
                    )
                )[0][0]
            else:
                prediction = model.predict(features_df.values)[0]
            
            return {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'predicted_price': float(prediction),
                'model_type': best_model_type,
                'confidence': self._calculate_confidence(prediction, features_df)
            }
            
        except Exception as e:
            logger.error(f"Error running real-time prediction: {str(e)}")
            raise

    def _calculate_confidence(self, prediction: float, 
                            features_df: pd.DataFrame) -> float:
        """Calculate prediction confidence based on feature values"""
        # TODO: Implement confidence calculation based on feature values
        # This is a placeholder implementation
        return 0.9  # Default confidence score
class PipelineManager:
    def __init__(self, pipeline_config: Dict = None):
        """
        Initialize pipeline manager
        
        Args:
            pipeline_config: Pipeline configuration dictionary
        """
        self.pipeline_config = pipeline_config or PredictionPipeline._load_default_config()
        self.active_pipelines = {}
        
    def create_pipeline(self, pipeline_name: str, 
                      pipeline_config: Optional[Dict] = None) -> PredictionPipeline:
        """
        Create a new pipeline instance
        
        Args:
            pipeline_name: Name of the pipeline
            pipeline_config: Optional pipeline configuration
            
        Returns:
            PredictionPipeline instance
        """
        if pipeline_config is None:
            pipeline_config = self.pipeline_config
            
        pipeline = PredictionPipeline(
            pipeline_config=pipeline_config,
            pipeline_dir=os.path.join('pipelines', pipeline_name)
        )
        
        self.active_pipelines[pipeline_name] = pipeline
        return pipeline

    def get_pipeline(self, pipeline_name: str) -> Optional[PredictionPipeline]:
        """
        Get existing pipeline instance
        
        Args:
            pipeline_name: Name of the pipeline
            
        Returns:
            PredictionPipeline instance or None if not found
        """
        return self.active_pipelines.get(pipeline_name)

    def list_pipelines(self) -> List[str]:
        """List all active pipelines"""
        return list(self.active_pipelines.keys())

    def remove_pipeline(self, pipeline_name: str) -> None:
        """
        Remove a pipeline instance
        
        Args:
            pipeline_name: Name of the pipeline to remove
        """
        if pipeline_name in self.active_pipelines:
            del self.active_pipelines[pipeline_name]
