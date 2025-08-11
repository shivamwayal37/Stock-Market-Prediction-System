from mlflow_config import get_model_uri, log_model, load_model
from mlflow.tracking import MlflowClient
import mlflow
import os
from datetime import datetime
import json

class ModelVersioning:
    def __init__(self):
        self.client = MlflowClient()
        self.model_registry = {
            'linear': 'linear_regression_model',
            'lstm': 'lstm_model',
            'rf': 'random_forest_model',
            'xgboost': 'xgboost_model',
            'prophet': 'prophet_model',
            'ensemble': 'ensemble_model'
        }

    def get_model_versions(self, model_type):
        """Get all versions of a model"""
        model_name = self.model_registry.get(model_type)
        if not model_name:
            raise ValueError(f"Unknown model type: {model_type}")

        versions = self.client.search_model_versions(f"name='{model_name}'")
        return [{
            'version': v.version,
            'stage': v.current_stage,
            'creation_time': datetime.fromtimestamp(v.creation_time/1000).isoformat(),
            'description': v.description,
            'tags': json.loads(v.tags) if v.tags else {}
        } for v in versions]

    def promote_model(self, model_type, version, stage='Production'):
        """Promote a model version to a specific stage"""
        model_name = self.model_registry.get(model_type)
        if not model_name:
            raise ValueError(f"Unknown model type: {model_type}")

        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage
        )
        return f"Model {model_name} version {version} promoted to {stage}"

    def archive_model(self, model_type, version):
        """Archive a model version"""
        model_name = self.model_registry.get(model_type)
        if not model_name:
            raise ValueError(f"Unknown model type: {model_type}")

        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage='Archived'
        )
        return f"Model {model_name} version {version} archived"

    def get_model_metadata(self, model_type, version=None):
        """Get metadata for a specific model version"""
        model_name = self.model_registry.get(model_type)
        if not model_name:
            raise ValueError(f"Unknown model type: {model_type}")

        if version:
            version_info = self.client.get_model_version(
                name=model_name,
                version=version
            )
            return {
                'version': version_info.version,
                'stage': version_info.current_stage,
                'creation_time': datetime.fromtimestamp(version_info.creation_time/1000).isoformat(),
                'description': version_info.description,
                'tags': json.loads(version_info.tags) if version_info.tags else {},
                'run_id': version_info.run_id
            }
        else:
            versions = self.get_model_versions(model_type)
            return versions

    def get_production_model(self, model_type):
        """Get the current production model"""
        model_name = self.model_registry.get(model_type)
        if not model_name:
            raise ValueError(f"Unknown model type: {model_type}")

        versions = self.get_model_versions(model_type)
        production_versions = [v for v in versions if v['stage'] == 'Production']
        if not production_versions:
            raise ValueError(f"No production version found for model {model_type}")

        # Get the latest production version
        latest_version = max(production_versions, key=lambda x: x['version'])
        return load_model(model_type, latest_version['version'])

    def create_model_version(self, model, model_type, params, metrics, tags=None):
        """Create a new model version"""
        run_id = log_model(model, model_type, params, metrics, tags)
        return {
            'run_id': run_id,
            'model_type': model_type,
            'params': params,
            'metrics': metrics,
            'tags': tags
        }

    def rollback_model(self, model_type, version):
        """Rollback to a previous version"""
        model_name = self.model_registry.get(model_type)
        if not model_name:
            raise ValueError(f"Unknown model type: {model_type}")

        # Get current production version
        versions = self.get_model_versions(model_type)
        production_versions = [v for v in versions if v['stage'] == 'Production']
        if not production_versions:
            raise ValueError(f"No production version found for model {model_type}")

        current_version = max(production_versions, key=lambda x: x['version'])
        
        # Archive current version
        self.archive_model(model_type, current_version['version'])
        
        # Promote requested version to production
        self.promote_model(model_type, version, 'Production')
        return f"Rolled back to version {version} of {model_type}"
