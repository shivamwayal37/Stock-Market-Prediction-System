from flask import Flask, jsonify, request
from mlflow_config import get_model_uri, load_model
from mlflow.tracking import MlflowClient
from model_versioning import ModelVersioning
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
model_versioning = ModelVersioning()
client = MlflowClient()

@app.route('/api/models/<model_type>/versions', methods=['GET'])
def get_model_versions(model_type):
    """Get all versions of a model"""
    try:
        versions = model_versioning.get_model_versions(model_type)
        return jsonify(versions)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/models/<model_type>/versions/<version>', methods=['GET'])
def get_model_metadata(model_type, version):
    """Get metadata for a specific model version"""
    try:
        metadata = model_versioning.get_model_metadata(model_type, version)
        return jsonify(metadata)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/models/<model_type>/versions/<version>/promote', methods=['POST'])
def promote_model(model_type, version):
    """Promote a model version to production"""
    try:
        stage = request.json.get('stage', 'Production')
        result = model_versioning.promote_model(model_type, version, stage)
        return jsonify({'message': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/models/<model_type>/versions/<version>/archive', methods=['POST'])
def archive_model(model_type, version):
    """Archive a model version"""
    try:
        result = model_versioning.archive_model(model_type, version)
        return jsonify({'message': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/models/<model_type>/production', methods=['GET'])
def get_production_model(model_type):
    """Get current production model"""
    try:
        model = model_versioning.get_production_model(model_type)
        return jsonify({'model': model})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/models/<model_type>/versions/<version>/metrics', methods=['POST'])
def log_metrics(model_type, version):
    """Log metrics for a model version"""
    try:
        metrics = request.json.get('metrics', {})
        model_name = model_versioning.model_registry.get(model_type)
        if not model_name:
            raise ValueError(f"Unknown model type: {model_type}")

        run = client.get_run(
            client.get_model_version(
                name=model_name,
                version=version
            ).run_id
        )
        
        for metric_name, value in metrics.items():
            client.log_metric(
                run_id=run.info.run_id,
                key=metric_name,
                value=value,
                step=run.data.metrics.get('step', 0) + 1
            )
        
        return jsonify({'message': 'Metrics logged successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)
