"""
Application entry point for the RiskModel Financial Risk Assessment System.
"""
from app import create_app
from config import get_run_config


app = create_app()

if __name__ == '__main__':
    cfg = get_run_config()
    app.run(debug=cfg['debug'], host=cfg['host'], port=cfg['port'])
