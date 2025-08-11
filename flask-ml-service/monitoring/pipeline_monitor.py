import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
import logging
import json
from datetime import datetime, timedelta
import os
from prometheus_client import Gauge, Counter, Histogram, start_http_server
import mlflow
from mlflow.tracking import MlflowClient
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import dash_bootstrap_components as dbc

logger = logging.getLogger(__name__)

class PipelineMonitor:
    def __init__(self, config: Dict, monitoring_port: int = 8000):
        """
        Initialize pipeline monitor
        
        Args:
            config: Monitoring configuration
            monitoring_port: Port for Prometheus metrics server
        """
        self.config = config
        self.metrics = {}
        self.init_prometheus_metrics()
        self.init_dashboard()
        start_http_server(monitoring_port)
        
    def init_prometheus_metrics(self):
        """Initialize Prometheus metrics"""
        # Model performance metrics
        self.metrics['model_accuracy'] = Gauge(
            'model_accuracy',
            'Model accuracy metrics',
            ['model_type', 'symbol', 'metric_type']
        )
        
        self.metrics['prediction_latency'] = Histogram(
            'prediction_latency_seconds',
            'Prediction latency in seconds',
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0]
        )
        
        self.metrics['prediction_count'] = Counter(
            'prediction_count',
            'Number of predictions made',
            ['model_type', 'symbol']
        )
        
        # Data quality metrics
        self.metrics['data_quality'] = Gauge(
            'data_quality_score',
            'Data quality score',
            ['symbol', 'check_type']
        )
        
        # Model drift metrics
        self.metrics['model_drift'] = Gauge(
            'model_drift_score',
            'Model drift score',
            ['model_type', 'symbol', 'drift_type']
        )
        
    def init_dashboard(self):
        """Initialize Dash dashboard"""
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        
        # Layout
        self.app.layout = dbc.Container([
            dbc.Row([
                dbc.Col(html.H1("Stock Market Prediction Pipeline Monitor"), className="text-center mb-4")
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Model Performance"),
                        dbc.CardBody([
                            dcc.Graph(id='model-performance'),
                            dcc.Interval(id='model-update', interval=5000)
                        ])
                    ])
                ], width=6),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Prediction Metrics"),
                        dbc.CardBody([
                            dcc.Graph(id='prediction-metrics'),
                            dcc.Interval(id='metrics-update', interval=5000)
                        ])
                    ])
                ], width=6)
            ]),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Data Quality"),
                        dbc.CardBody([
                            dcc.Graph(id='data-quality'),
                            dcc.Interval(id='quality-update', interval=5000)
                        ])
                    ])
                ], width=6),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader("Model Drift"),
                        dbc.CardBody([
                            dcc.Graph(id='model-drift'),
                            dcc.Interval(id='drift-update', interval=5000)
                        ])
                    ])
                ], width=6)
            ])
        ])
        
        # Callbacks
        self.app.callback(
            Output('model-performance', 'figure'),
            [Input('model-update', 'n_intervals')]
        )(self.update_model_performance)
        
        self.app.callback(
            Output('prediction-metrics', 'figure'),
            [Input('metrics-update', 'n_intervals')]
        )(self.update_prediction_metrics)
        
        self.app.callback(
            Output('data-quality', 'figure'),
            [Input('quality-update', 'n_intervals')]
        )(self.update_data_quality)
        
        self.app.callback(
            Output('model-drift', 'figure'),
            [Input('drift-update', 'n_intervals')]
        )(self.update_model_drift)
        
    def update_model_performance(self, n):
        """Update model performance graph"""
        # Get latest metrics from MLflow
        client = MlflowClient()
        runs = client.search_runs(
            experiment_ids=["0"],
            filter_string="tags.run_type = 'pipeline_run'",
            order_by=["metrics.val_r2 DESC"]
        )
        
        # Create figure
        fig = make_subplots(rows=1, cols=2, subplot_titles=("R2 Score", "MSE"))
        
        # Add traces
        for run in runs[:5]:
            metrics = run.data.metrics
            fig.add_trace(
                go.Bar(
                    x=[run.data.params['model_type']],
                    y=[metrics['val_r2']],
                    name=f"{run.data.params['model_type']}",
                    marker_color='blue'
                ),
                row=1, col=1
            )
            fig.add_trace(
                go.Bar(
                    x=[run.data.params['model_type']],
                    y=[metrics['val_mse']],
                    name=f"{run.data.params['model_type']}",
                    marker_color='red'
                ),
                row=1, col=2
            )
        
        fig.update_layout(
            title_text="Model Performance Comparison",
            showlegend=False
        )
        
        return fig

    def update_prediction_metrics(self, n):
        """Update prediction metrics graph"""
        # Get metrics from Prometheus
        metrics = {
            'latency': self.metrics['prediction_latency'].collect()[0].samples,
            'count': self.metrics['prediction_count'].collect()[0].samples
        }
        
        # Create figure
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Prediction Latency", "Prediction Count"))
        
        # Add traces
        fig.add_trace(
            go.Histogram(
                x=[sample.value for sample in metrics['latency']],
                name="Latency",
                marker_color='green'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(
                x=[sample.labels['symbol'] for sample in metrics['count']],
                y=[sample.value for sample in metrics['count']],
                name="Count",
                marker_color='purple'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="Prediction Metrics",
            showlegend=False
        )
        
        return fig

    def update_data_quality(self, n):
        """Update data quality graph"""
        # Get latest quality metrics
        quality_metrics = {
            'missing': self.metrics['data_quality'].labels(symbol='*', check_type='missing').collect()[0].samples,
            'outliers': self.metrics['data_quality'].labels(symbol='*', check_type='outliers').collect()[0].samples
        }
        
        # Create figure
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Missing Values", "Outliers"))
        
        # Add traces
        fig.add_trace(
            go.Bar(
                x=[sample.labels['symbol'] for sample in quality_metrics['missing']],
                y=[sample.value for sample in quality_metrics['missing']],
                name="Missing",
                marker_color='orange'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(
                x=[sample.labels['symbol'] for sample in quality_metrics['outliers']],
                y=[sample.value for sample in quality_metrics['outliers']],
                name="Outliers",
                marker_color='red'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="Data Quality Metrics",
            showlegend=False
        )
        
        return fig

    def update_model_drift(self, n):
        """Update model drift graph"""
        # Get drift metrics
        drift_metrics = {
            'feature': self.metrics['model_drift'].labels(model_type='*', drift_type='feature').collect()[0].samples,
            'prediction': self.metrics['model_drift'].labels(model_type='*', drift_type='prediction').collect()[0].samples
        }
        
        # Create figure
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Feature Drift", "Prediction Drift"))
        
        # Add traces
        fig.add_trace(
            go.Scatter(
                x=[sample.labels['model_type'] for sample in drift_metrics['feature']],
                y=[sample.value for sample in drift_metrics['feature']],
                name="Feature Drift",
                mode='markers',
                marker_color='blue'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=[sample.labels['model_type'] for sample in drift_metrics['prediction']],
                y=[sample.value for sample in drift_metrics['prediction']],
                name="Prediction Drift",
                mode='markers',
                marker_color='green'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="Model Drift Detection",
            showlegend=False
        )
        
        return fig

    def start(self, dashboard_port: int = 8050):
        """Start the monitoring service"""
        # Start Dash server
        self.app.run_server(port=dashboard_port, debug=True)

class PipelineMonitorClient:
    def __init__(self, monitor: PipelineMonitor):
        """Initialize monitor client"""
        self.monitor = monitor
        
    def log_prediction(self, model_type: str, symbol: str, latency: float):
        """Log prediction metrics"""
        self.monitor.metrics['prediction_latency'].observe(latency)
        self.monitor.metrics['prediction_count'].labels(model_type, symbol).inc()
        
    def log_data_quality(self, symbol: str, quality_score: float, check_type: str):
        """Log data quality metrics"""
        self.monitor.metrics['data_quality'].labels(symbol, check_type).set(quality_score)
        
    def log_model_drift(self, model_type: str, symbol: str, drift_score: float, drift_type: str):
        """Log model drift metrics"""
        self.monitor.metrics['model_drift'].labels(model_type, symbol, drift_type).set(drift_score)
