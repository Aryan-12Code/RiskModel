"""
Tests for backend safety fixes:
- DB prediction save status & error reporting in /api/predict and /api/batch-predict
- Removal of pickle fallback in _load_model and _load_preprocessor
- Rejection of bool, NaN, and infinity in numeric input validation
- CORS origin restriction via CORS_ORIGINS
- Safe defaults in run.py (debug off, host 127.0.0.1)
"""
import json
import os
import pickle
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

VALID_APPLICANT = {
    "age": 35,
    "income": 65000,
    "employment_length": 8,
    "loan_amount": 15000,
    "interest_rate": 7.5,
    "credit_score": 720,
    "debt_to_income": 0.28,
    "num_credit_lines": 5,
    "num_late_payments": 0,
    "loan_purpose": "home_improvement",
    "home_ownership": "mortgage",
    "annual_revenue": 65000,
    "monthly_expenses": 3200,
    "savings_balance": 12000,
}


@pytest.fixture
def client():
    """Create a Flask test client using the testing configuration."""
    from app import create_app
    from auth import create_user
    from database import create_tables

    app = create_app('testing')
    app.config['TESTING'] = True
    create_tables(app.config['DATABASE_URI'])
    try:
        create_user(app.config['DATABASE_URI'], 'admin', 'admin123', 'admin')
    except ValueError:
        pass

    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def auth_token(client):
    """Obtain a JWT token for authenticated requests."""
    response = client.post(
        '/api/auth/login',
        data=json.dumps({'username': 'admin', 'password': 'admin123'}),
        content_type='application/json',
    )
    assert response.status_code == 200
    return json.loads(response.data)['token']


class TestPredictionSaveStatus:
    """Tests for prediction_saved and save_error reporting."""

    def test_predict_db_save_success_sets_prediction_saved_true(self, client, auth_token):
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {auth_token}',
        }
        response = client.post(
            '/api/predict',
            data=json.dumps(VALID_APPLICANT),
            headers=headers,
        )
        assert response.status_code == 200
        body = json.loads(response.data)
        assert body.get('prediction_saved') is True
        assert body.get('data', {}).get('prediction_saved') is True
        assert 'save_error' not in body
        assert body.get('status') == 'success'

    def test_predict_db_save_failure_returns_prediction_with_saved_false(
        self, client, auth_token, monkeypatch
    ):
        import api.routes

        def fail_log(*args, **kwargs):
            raise RuntimeError("DB write exploded")

        monkeypatch.setattr(api.routes, 'log_prediction', fail_log)

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {auth_token}',
        }
        response = client.post(
            '/api/predict',
            data=json.dumps(VALID_APPLICANT),
            headers=headers,
        )
        assert response.status_code == 200
        body = json.loads(response.data)
        assert 'risk_score' in body
        assert 'risk_level' in body
        assert body.get('prediction_saved') is False
        assert body.get('data', {}).get('prediction_saved') is False
        assert body.get('save_error')
        assert body.get('data', {}).get('save_error')
        assert body.get('status') != 'success'

    def test_batch_predict_db_save_success_per_item(self, client, auth_token):
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {auth_token}',
        }
        response = client.post(
            '/api/batch-predict',
            data=json.dumps([VALID_APPLICANT, VALID_APPLICANT]),
            headers=headers,
        )
        assert response.status_code == 200
        body = json.loads(response.data)
        predictions = body['data']['predictions']
        assert len(predictions) == 2
        for item in predictions:
            assert item.get('prediction_saved') is True
            assert 'save_error' not in item
        assert body.get('status') == 'success'

    def test_batch_predict_db_save_failure_per_item(
        self, client, auth_token, monkeypatch
    ):
        import api.routes

        calls = {'count': 0}

        def fail_second_only(*args, **kwargs):
            calls['count'] += 1
            if calls['count'] == 2:
                raise RuntimeError("DB write failed on item 2")

        monkeypatch.setattr(api.routes, 'log_prediction', fail_second_only)

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {auth_token}',
        }
        response = client.post(
            '/api/batch-predict',
            data=json.dumps([VALID_APPLICANT, VALID_APPLICANT]),
            headers=headers,
        )
        assert response.status_code == 200
        body = json.loads(response.data)
        predictions = body['data']['predictions']
        assert len(predictions) == 2
        assert predictions[0].get('prediction_saved') is True
        assert 'save_error' not in predictions[0]
        assert predictions[1].get('prediction_saved') is False
        assert predictions[1].get('save_error')
        assert body.get('status') != 'success'


class TestNoPickleFallback:
    """Tests that _load_model and _load_preprocessor do not fall back to pickle.load."""

    def test_load_model_raises_without_pickle_fallback(self, client, tmp_path, monkeypatch):
        import joblib
        import api.routes

        fake_model_path = tmp_path / "bad_model.pkl"
        with open(fake_model_path, 'wb') as fh:
            pickle.dump({'not': 'joblib'}, fh)

        pickle_called = False

        def forbid_pickle(*args, **kwargs):
            nonlocal pickle_called
            pickle_called = True
            raise AssertionError("pickle.load must not be called as a fallback")

        def fail_joblib(path):
            raise ValueError("joblib failed to load model")

        monkeypatch.setattr(api.routes, '_model', None)
        monkeypatch.setattr(joblib, 'load', fail_joblib)
        monkeypatch.setattr(pickle, 'load', forbid_pickle)

        app = client.application
        with app.app_context():
            monkeypatch.setitem(app.config, 'MODEL_PATH', str(fake_model_path))
            with pytest.raises(ValueError, match="joblib failed to load model"):
                api.routes._load_model()

        assert not pickle_called

    def test_load_preprocessor_raises_without_pickle_fallback(self, client, tmp_path, monkeypatch):
        import joblib
        import api.routes

        fake_pp_path = tmp_path / "bad_preprocessor.pkl"
        with open(fake_pp_path, 'wb') as fh:
            pickle.dump({'not': 'joblib'}, fh)

        pickle_called = False

        def forbid_pickle(*args, **kwargs):
            nonlocal pickle_called
            pickle_called = True
            raise AssertionError("pickle.load must not be called as a fallback")

        def fail_joblib(path):
            raise ValueError("joblib failed to load preprocessor")

        monkeypatch.setattr(api.routes, '_preprocessor', None)
        monkeypatch.setattr(joblib, 'load', fail_joblib)
        monkeypatch.setattr(pickle, 'load', forbid_pickle)

        app = client.application
        with app.app_context():
            monkeypatch.setitem(app.config, 'PREPROCESSOR_PATH', str(fake_pp_path))
            with pytest.raises(ValueError, match="joblib failed to load preprocessor"):
                api.routes._load_preprocessor()

        assert not pickle_called


class TestValidatorNumericEdgeCases:
    """Tests that validators reject bool, NaN, and infinity for numeric fields."""

    @pytest.mark.parametrize("bad_value", [True, False, float("nan"), float("inf"), float("-inf")])
    def test_validator_rejects_bool_nan_inf(self, bad_value):
        from api.validators import validate_prediction_input

        payload = dict(VALID_APPLICANT)
        payload["income"] = bad_value
        with pytest.raises(ValueError):
            validate_prediction_input(payload)


class TestCorsRestrictions:
    """Tests that CORS is disabled unless CORS_ORIGINS is explicitly set."""

    def test_cors_unset_sends_no_allow_origin_header(self, monkeypatch):
        from app import create_app

        monkeypatch.delenv('CORS_ORIGINS', raising=False)
        app = create_app('testing')
        with app.test_client() as test_client:
            response = test_client.get(
                '/api/health',
                headers={'Origin': 'https://evil.example.com'},
            )
            assert response.status_code == 200
            assert 'Access-Control-Allow-Origin' not in response.headers

    def test_cors_set_allows_only_listed_origin(self, monkeypatch):
        from app import create_app

        monkeypatch.setenv('CORS_ORIGINS', 'https://allowed.example.com')
        app = create_app('testing')
        with app.test_client() as test_client:
            allowed_resp = test_client.get(
                '/api/health',
                headers={'Origin': 'https://allowed.example.com'},
            )
            assert allowed_resp.status_code == 200
            assert allowed_resp.headers.get('Access-Control-Allow-Origin') == 'https://allowed.example.com'

            blocked_resp = test_client.get(
                '/api/health',
                headers={'Origin': 'https://evil.example.com'},
            )
            assert blocked_resp.status_code == 200
            assert 'Access-Control-Allow-Origin' not in blocked_resp.headers


class TestRunConfigDefaults:
    """Tests that run.py defaults to debug off and host 127.0.0.1."""

    def test_run_config_defaults(self, monkeypatch):
        import run

        monkeypatch.delenv('FLASK_DEBUG', raising=False)
        monkeypatch.delenv('FLASK_HOST', raising=False)
        cfg = run.get_run_config()
        assert cfg['debug'] is False
        assert cfg['host'] == '127.0.0.1'

    def test_run_config_env_overrides(self, monkeypatch):
        import run

        monkeypatch.setenv('FLASK_DEBUG', '1')
        monkeypatch.setenv('FLASK_HOST', '0.0.0.0')
        cfg = run.get_run_config()
        assert cfg['debug'] is True
        assert cfg['host'] == '0.0.0.0'


SAFE_SAVE_ERROR = "Prediction generated successfully but could not be saved."
INTERNAL_DB_ERROR = "INTERNAL_DATABASE_ERROR_123"


class TestDatabaseErrorDisclosure:
    """Regression tests ensuring DB exceptions are never exposed in API responses."""

    def test_predict_masks_db_exception_and_logs_error(
        self, client, auth_token, monkeypatch, caplog
    ):
        import logging
        import api.routes

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {auth_token}',
        }

        baseline_resp = client.post(
            '/api/predict',
            data=json.dumps(VALID_APPLICANT),
            headers=headers,
        )
        assert baseline_resp.status_code == 200
        baseline = json.loads(baseline_resp.data)

        def fail_log(*args, **kwargs):
            raise RuntimeError(INTERNAL_DB_ERROR)

        monkeypatch.setattr(api.routes, 'log_prediction', fail_log)

        with caplog.at_level(logging.ERROR, logger='api.routes'):
            response = client.post(
                '/api/predict',
                data=json.dumps(VALID_APPLICANT),
                headers=headers,
            )

        assert response.status_code == 200
        raw_text = response.get_data(as_text=True)
        body = json.loads(raw_text)

        assert body['risk_score'] == baseline['risk_score']
        assert body['risk_level'] == baseline['risk_level']
        assert body['data']['risk_score'] == baseline['data']['risk_score']
        assert body['data']['risk_level'] == baseline['data']['risk_level']
        assert body['prediction_saved'] is False
        assert body['data']['prediction_saved'] is False
        assert body['status'] == 'partial_success'
        assert body['save_error'] == SAFE_SAVE_ERROR
        assert body['data']['save_error'] == SAFE_SAVE_ERROR
        assert INTERNAL_DB_ERROR not in raw_text
        assert any(
            record.levelno == logging.ERROR and INTERNAL_DB_ERROR in record.getMessage()
            for record in caplog.records
        )

    def test_batch_predict_masks_db_exception_and_logs_error(
        self, client, auth_token, monkeypatch, caplog
    ):
        import logging
        import api.routes

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {auth_token}',
        }

        baseline_resp = client.post(
            '/api/batch-predict',
            data=json.dumps([VALID_APPLICANT]),
            headers=headers,
        )
        assert baseline_resp.status_code == 200
        baseline_item = json.loads(baseline_resp.data)['data']['predictions'][0]

        def fail_log(*args, **kwargs):
            raise RuntimeError(INTERNAL_DB_ERROR)

        monkeypatch.setattr(api.routes, 'log_prediction', fail_log)

        with caplog.at_level(logging.ERROR, logger='api.routes'):
            response = client.post(
                '/api/batch-predict',
                data=json.dumps([VALID_APPLICANT]),
                headers=headers,
            )

        assert response.status_code == 200
        raw_text = response.get_data(as_text=True)
        body = json.loads(raw_text)
        predictions = body['data']['predictions']
        assert len(predictions) == 1
        item = predictions[0]

        assert item['risk_score'] == baseline_item['risk_score']
        assert item['risk_level'] == baseline_item['risk_level']
        assert item['prediction_saved'] is False
        assert body['status'] == 'partial_success'
        assert item['save_error'] == SAFE_SAVE_ERROR
        assert INTERNAL_DB_ERROR not in raw_text
        assert any(
            record.levelno == logging.ERROR and INTERNAL_DB_ERROR in record.getMessage()
            for record in caplog.records
        )

    def test_batch_predict_mixed_save_outcomes_preserves_order_and_count(
        self, client, auth_token, monkeypatch, caplog
    ):
        import logging
        import api.routes

        applicants = [
            dict(VALID_APPLICANT, credit_score=600),
            dict(VALID_APPLICANT, credit_score=720),
            dict(VALID_APPLICANT, credit_score=800),
        ]
        stub_results = [
            {
                'risk_score': 0.71,
                'risk_level': 'high',
                'shap_available': False,
                'shap_explanation': None,
                'average_of_xgboost_and_lightgbm_shap_values': None,
                'shap_error': 'stub',
            },
            {
                'risk_score': 0.42,
                'risk_level': 'medium',
                'shap_available': False,
                'shap_explanation': None,
                'average_of_xgboost_and_lightgbm_shap_values': None,
                'shap_error': 'stub',
            },
            {
                'risk_score': 0.12,
                'risk_level': 'low',
                'shap_available': False,
                'shap_explanation': None,
                'average_of_xgboost_and_lightgbm_shap_values': None,
                'shap_error': 'stub',
            },
        ]

        predict_idx = {'i': 0}

        def stub_predict_single(data):
            res = dict(stub_results[predict_idx['i']])
            predict_idx['i'] += 1
            return res

        save_idx = {'i': 0}

        def mixed_log_prediction(*args, **kwargs):
            save_idx['i'] += 1
            if save_idx['i'] == 2:
                raise RuntimeError(INTERNAL_DB_ERROR)

        monkeypatch.setattr(api.routes, '_predict_single', stub_predict_single)
        monkeypatch.setattr(api.routes, 'log_prediction', mixed_log_prediction)

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {auth_token}',
        }
        with caplog.at_level(logging.ERROR, logger='api.routes'):
            response = client.post(
                '/api/batch-predict',
                data=json.dumps(applicants),
                headers=headers,
            )

        assert response.status_code == 200
        raw_text = response.get_data(as_text=True)
        body = json.loads(raw_text)
        predictions = body['data']['predictions']

        assert len(predictions) == 3
        assert [p['risk_score'] for p in predictions] == [0.71, 0.42, 0.12]
        assert [p['risk_level'] for p in predictions] == ['high', 'medium', 'low']
        assert [p['prediction_saved'] for p in predictions] == [True, False, True]
        assert 'save_error' not in predictions[0]
        assert predictions[1]['save_error'] == SAFE_SAVE_ERROR
        assert 'save_error' not in predictions[2]
        assert body['status'] == 'partial_success'
        assert '1 failed to save' in body['message']
        assert INTERNAL_DB_ERROR not in raw_text
        assert any(
            record.levelno == logging.ERROR and INTERNAL_DB_ERROR in record.getMessage()
            for record in caplog.records
        )


class TestSharedRuntimeConfig:
    """Regression tests ensuring app.py and run.py share config.get_run_config()."""

    def test_get_run_config_shared_from_config_module(self):
        import app
        import config
        import run

        assert config.get_run_config is run.get_run_config
        assert config.get_run_config is app.get_run_config

    def test_app_and_run_main_use_shared_config_defaults(self, monkeypatch):
        import runpy
        from flask import Flask

        monkeypatch.delenv('FLASK_DEBUG', raising=False)
        monkeypatch.delenv('FLASK_HOST', raising=False)
        monkeypatch.setenv('FLASK_ENV', 'testing')

        calls = []

        def fake_run(self, host=None, port=None, debug=None, **kwargs):
            calls.append({'host': host, 'port': port, 'debug': debug})

        monkeypatch.setattr(Flask, 'run', fake_run)

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        runpy.run_path(os.path.join(project_root, 'app.py'), run_name='__main__')
        runpy.run_path(os.path.join(project_root, 'run.py'), run_name='__main__')

        assert calls == [
            {'host': '127.0.0.1', 'port': 5000, 'debug': False},
            {'host': '127.0.0.1', 'port': 5000, 'debug': False},
        ]

    def test_app_and_run_main_respect_env_overrides(self, monkeypatch):
        import runpy
        from flask import Flask

        monkeypatch.setenv('FLASK_DEBUG', '1')
        monkeypatch.setenv('FLASK_HOST', '0.0.0.0')
        monkeypatch.setenv('FLASK_ENV', 'testing')

        calls = []

        def fake_run(self, host=None, port=None, debug=None, **kwargs):
            calls.append({'host': host, 'port': port, 'debug': debug})

        monkeypatch.setattr(Flask, 'run', fake_run)

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        runpy.run_path(os.path.join(project_root, 'app.py'), run_name='__main__')
        runpy.run_path(os.path.join(project_root, 'run.py'), run_name='__main__')

        assert calls == [
            {'host': '0.0.0.0', 'port': 5000, 'debug': True},
            {'host': '0.0.0.0', 'port': 5000, 'debug': True},
        ]


class TestCentralizedCorsParsing:
    """Regression tests for centralized CORS_ORIGINS parsing in config.py."""

    def test_get_cors_origins_handles_whitespace_multiple_and_empty_entries(self, monkeypatch):
        import config

        monkeypatch.delenv('CORS_ORIGINS', raising=False)
        assert config.get_cors_origins() == []

        monkeypatch.setenv('CORS_ORIGINS', '   ,  , ')
        assert config.get_cors_origins() == []

        monkeypatch.setenv(
            'CORS_ORIGINS',
            '  https://a.example.com , , https://b.example.com  , ',
        )
        assert config.get_cors_origins() == [
            'https://a.example.com',
            'https://b.example.com',
        ]

    def test_create_app_respects_cors_env_changes_between_calls(self, monkeypatch):
        from app import create_app

        monkeypatch.delenv('CORS_ORIGINS', raising=False)
        app1 = create_app('testing')
        assert app1.config['CORS_ORIGINS'] == []
        with app1.test_client() as client1:
            resp = client1.get(
                '/api/health',
                headers={'Origin': 'https://a.example.com'},
            )
            assert resp.status_code == 200
            assert 'Access-Control-Allow-Origin' not in resp.headers

        monkeypatch.setenv(
            'CORS_ORIGINS',
            '  https://a.example.com , , https://b.example.com  , ',
        )
        app2 = create_app('testing')
        assert app2.config['CORS_ORIGINS'] == [
            'https://a.example.com',
            'https://b.example.com',
        ]
        with app2.test_client() as client2:
            resp_a = client2.get(
                '/api/health',
                headers={'Origin': 'https://a.example.com'},
            )
            assert resp_a.headers.get('Access-Control-Allow-Origin') == 'https://a.example.com'

            resp_b = client2.get(
                '/api/health',
                headers={'Origin': 'https://b.example.com'},
            )
            assert resp_b.headers.get('Access-Control-Allow-Origin') == 'https://b.example.com'

            resp_evil = client2.get(
                '/api/health',
                headers={'Origin': 'https://evil.example.com'},
            )
            assert 'Access-Control-Allow-Origin' not in resp_evil.headers

        monkeypatch.setenv('CORS_ORIGINS', '')
        app3 = create_app('testing')
        assert app3.config['CORS_ORIGINS'] == []
        with app3.test_client() as client3:
            resp = client3.get(
                '/api/health',
                headers={'Origin': 'https://a.example.com'},
            )
            assert resp.status_code == 200
            assert 'Access-Control-Allow-Origin' not in resp.headers
