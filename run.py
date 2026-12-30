"""
Application entry point for the RiskModel Financial Risk Assessment System.
"""
from app import create_app
from config import get_run_config


_app = None


def __getattr__(name):
    """Lazily create the WSGI app only when `run.app` is accessed."""
    global _app
    if name == 'app':
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == '__main__':
    cfg = get_run_config()
    application = create_app()
    application.run(debug=cfg['debug'], host=cfg['host'], port=cfg['port'])
