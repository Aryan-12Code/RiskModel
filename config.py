"""
Configuration module for the RiskModel Flask application.

Provides base and environment-specific configuration classes for
development, testing, and production environments.
"""

import os

from dotenv import load_dotenv

# Load .env before any Config class reads os.environ (skipped during tests)
if os.environ.get('RISKMODEL_SKIP_DOTENV') != '1':
    load_dotenv()

# Base directory of the project
BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def get_cors_origins():
    """Parse allowed CORS origins from the CORS_ORIGINS environment variable."""
    return [
        origin.strip()
        for origin in os.environ.get('CORS_ORIGINS', '').split(',')
        if origin.strip()
    ]


def get_run_config():
    """Return server run configuration from environment variables."""
    return {
        'debug': os.environ.get('FLASK_DEBUG') == '1',
        'host': os.environ.get('FLASK_HOST', '127.0.0.1'),
        'port': 5000,
    }


class Config:
    """Base configuration class with default settings."""

    SECRET_KEY = os.environ.get('SECRET_KEY')
    DEBUG = False
    TESTING = False

    # Database
    DATABASE_URI = os.environ.get(
        'DATABASE_URI',
        os.path.join(BASE_DIR, 'riskmodel.db')
    )

    # Model paths
    MODEL_PATH = os.path.join(BASE_DIR, 'models', 'ensemble_model.pkl')
    PREPROCESSOR_PATH = os.path.join(BASE_DIR, 'models', 'preprocessor.pkl')
    SHAP_DIR = os.path.join(BASE_DIR, 'static', 'shap')
    METRICS_PATH = os.environ.get(
        'METRICS_PATH',
        os.path.join(BASE_DIR, 'reports', 'metrics.json')
    )
    EVALUATION_REPORT_PATH = os.environ.get(
        'EVALUATION_REPORT_PATH',
        os.path.join(BASE_DIR, 'reports', 'model_evaluation.txt')
    )

    # MLflow
    MLFLOW_TRACKING_URI = os.environ.get(
        'MLFLOW_TRACKING_URI',
        os.path.join(BASE_DIR, 'mlruns')
    )

    # JWT settings
    JWT_EXPIRATION_HOURS = 24

    # CORS (empty disables cross-origin access)
    CORS_ORIGINS = get_cors_origins()

    # Logging
    LOG_LEVEL = 'INFO'
    LOG_FILE = os.path.join(BASE_DIR, 'riskmodel.log')


class DevelopmentConfig(Config):
    """Development environment configuration."""

    DEBUG = True
    LOG_LEVEL = 'DEBUG'


class ProductionConfig(Config):
    """Production environment configuration."""

    DEBUG = False
    LOG_LEVEL = 'WARNING'


class TestingConfig(Config):
    """Testing environment configuration."""

    SECRET_KEY = 'testing-secret-key-not-for-production'
    TESTING = True
    DEBUG = True
    DATABASE_URI = os.path.join(BASE_DIR, 'test_riskmodel.db')
    METRICS_PATH = os.path.join(BASE_DIR, 'reports', 'test_metrics.json')
    EVALUATION_REPORT_PATH = os.path.join(BASE_DIR, 'reports', 'test_model_evaluation.txt')
    LOG_LEVEL = 'DEBUG'


# Map of environment names to config classes
config_by_name = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig,
}
