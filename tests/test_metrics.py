"""
Regression tests for Task 10A genuine model evaluation metrics handling.

All tests use isolated tmp_path fixtures and never touch production models/,
reports/, static/shap/, data/, or databases.
"""
import json
import os
import sys

import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.metrics import (
    LABEL_LATEST_EVAL,
    LABEL_VERIFIED,
    accuracy_to_percentage,
    build_metrics_payload,
    compute_file_sha256,
    load_model_metrics,
    migrate_evaluation_report,
    parse_evaluation_report,
)


def _sample_results(ens_acc=0.7640, xgb_acc=0.7620, lgb_acc=0.7570):
    return {
        "XGBoost": {
            "accuracy": xgb_acc,
            "precision": 0.51,
            "recall": 0.49,
            "f1_score": 0.50,
            "roc_auc": 0.74,
            "cv_roc_auc": 0.73,
        },
        "LightGBM": {
            "accuracy": lgb_acc,
            "precision": 0.52,
            "recall": 0.48,
            "f1_score": 0.499,
            "roc_auc": 0.745,
            "cv_roc_auc": 0.735,
        },
        "Ensemble": {
            "accuracy": ens_acc,
            "precision": 0.53,
            "recall": 0.50,
            "f1_score": 0.514,
            "roc_auc": 0.75,
            "cv_roc_auc": 0.74,
        },
    }


SAMPLE_EVAL_REPORT = """RiskModel — Model Evaluation Report
==================================================

Model: XGBoost
------------------------------
  model_name: XGBoost
  accuracy: 0.7620
  precision: 0.4700
  recall: 0.4900
  f1_score: 0.4800
  roc_auc: 0.7400

              precision    recall  f1-score   support

           0       0.86      0.85      0.85       794
           1       0.47      0.49      0.48       206

    accuracy                           0.76      1000
  cv_roc_auc: 0.7300

Model: LightGBM
------------------------------
  model_name: LightGBM
  accuracy: 0.7570
  precision: 0.4600
  recall: 0.4800
  f1_score: 0.4700
  roc_auc: 0.7380
  cv_roc_auc: 0.7280

Model: Ensemble
------------------------------
  model_name: Ensemble
  accuracy: 0.7640
  precision: 0.4800
  recall: 0.5000
  f1_score: 0.4898
  roc_auc: 0.7450
  cv_roc_auc: 0.7360
"""


@pytest.fixture
def api_client(app_factory):
    """Create an isolated Flask test client with an authenticated user token."""
    app = app_factory("testing")
    from auth import create_user
    create_user(app.config["DATABASE_URI"], "metrics_admin", "secret123", "admin")
    with app.test_client() as client:
        login = client.post(
            "/api/auth/login",
            data=json.dumps({"username": "metrics_admin", "password": "secret123"}),
            content_type="application/json",
        )
        token = json.loads(login.data)["token"]
        yield client, {"Authorization": f"Bearer {token}"}


class TestMetricsLoader:
    """Unit tests for src/metrics.py."""

    def test_extracts_ensemble_accuracy_and_converts_percentage(self, tmp_path):
        model_file = tmp_path / "ensemble_model.pkl"
        model_file.write_bytes(b"fake-model-v1")
        metrics_file = tmp_path / "metrics.json"
        payload = build_metrics_payload(
            _sample_results(ens_acc=0.7640),
            n_train=4000,
            n_test=1000,
            model_path=str(model_file),
        )
        metrics_file.write_text(json.dumps(payload), encoding="utf-8")

        loaded = load_model_metrics(str(metrics_file), model_path=str(model_file))
        assert loaded["available"] is True
        assert loaded["status"] == "verified"
        assert loaded["verified_active_model"] is True
        assert loaded["accuracy_label"] == LABEL_VERIFIED
        assert loaded["ensemble_accuracy"] == pytest.approx(0.7640)
        assert loaded["ensemble_accuracy_pct"] == 76.4
        assert loaded["metrics"]["model_sha256"] == compute_file_sha256(str(model_file))
        assert loaded["metrics"]["test_sample_count"] == 1000
        assert loaded["metrics"]["evaluation_timestamp"]
        assert loaded["metrics"]["model_version"]

    @pytest.mark.parametrize(
        "raw_accuracy,expected_pct",
        [
            (0.8235, 82.4),
            (0.8240, 82.4),
            (0.7980, 79.8),
            (0.0050, 0.5),
            (0.0000, 0.0),
            (1.0000, 100.0),
            (0.7640, 76.4),
        ],
    )
    def test_accuracy_to_percentage_round_half_up(self, raw_accuracy, expected_pct):
        assert accuracy_to_percentage(raw_accuracy) == expected_pct

    def test_accuracy_to_percentage_rejects_invalid(self):
        assert accuracy_to_percentage(-0.01) is None
        assert accuracy_to_percentage(1.01) is None
        assert accuracy_to_percentage(True) is None
        assert accuracy_to_percentage("0.764") is None
        assert accuracy_to_percentage(float("nan")) is None
        assert accuracy_to_percentage(float("inf")) is None
        assert accuracy_to_percentage(None) is None

    def test_simulated_retraining_updates_metrics_and_model_hash(self, tmp_path):
        model_file = tmp_path / "ensemble_model.pkl"
        metrics_file = tmp_path / "metrics.json"

        # Initial training run
        model_file.write_bytes(b"model-run-1")
        payload_v1 = build_metrics_payload(_sample_results(ens_acc=0.7640), 800, 200, str(model_file))
        metrics_file.write_text(json.dumps(payload_v1), encoding="utf-8")
        res1 = load_model_metrics(str(metrics_file), str(model_file))
        assert res1["ensemble_accuracy_pct"] == 76.4

        # Simulated retrain with different model & accuracy
        model_file.write_bytes(b"model-run-2")
        stale_check = load_model_metrics(str(metrics_file), str(model_file))
        assert stale_check["status"] == "stale"
        assert stale_check["available"] is False
        assert stale_check["ensemble_accuracy_pct"] is None

        payload_v2 = build_metrics_payload(_sample_results(ens_acc=0.8235), 800, 200, str(model_file))
        metrics_file.write_text(json.dumps(payload_v2), encoding="utf-8")
        res2 = load_model_metrics(str(metrics_file), str(model_file))
        assert res2["status"] == "verified"
        assert res2["ensemble_accuracy_pct"] == 82.4
        assert res2["metrics"]["model_sha256"] != res1["metrics"]["model_sha256"]

    def test_model_association_never_claims_verified_when_model_missing_or_unreadable(self, tmp_path):
        model_file = tmp_path / "ensemble_model.pkl"
        model_file.write_bytes(b"original-model")
        metrics_file = tmp_path / "metrics.json"
        payload = build_metrics_payload(_sample_results(ens_acc=0.7980), 4000, 1000, str(model_file))
        metrics_file.write_text(json.dumps(payload), encoding="utf-8")

        # Remove model file while metrics still retain model_sha256
        model_file.unlink()
        loaded = load_model_metrics(str(metrics_file), model_path=str(model_file))
        assert loaded["available"] is True
        assert loaded["status"] == "unverified"
        assert loaded["verified_active_model"] is False
        assert loaded["accuracy_label"] == LABEL_LATEST_EVAL
        assert loaded["ensemble_accuracy_pct"] == 79.8

        # Both metrics JSON and evaluation report missing
        both_missing = load_model_metrics(
            metrics_path=str(tmp_path / "no_metrics.json"),
            model_path=str(tmp_path / "no_model.pkl"),
            evaluation_report_path=str(tmp_path / "no_report.txt"),
        )
        assert both_missing["available"] is False
        assert both_missing["status"] == "unavailable"
        assert both_missing["verified_active_model"] is False
        assert both_missing["ensemble_accuracy_pct"] is None

    def test_missing_metrics_file_returns_unavailable(self, tmp_path):
        loaded = load_model_metrics(str(tmp_path / "missing.json"))
        assert loaded["available"] is False
        assert loaded["status"] == "unavailable"
        assert loaded["ensemble_accuracy"] is None
        assert loaded["ensemble_accuracy_pct"] is None

    def test_invalid_json_returns_unavailable(self, tmp_path):
        metrics_file = tmp_path / "corrupt.json"
        metrics_file.write_text("{not valid json", encoding="utf-8")
        loaded = load_model_metrics(str(metrics_file))
        assert loaded["available"] is False
        assert loaded["status"] == "unavailable"
        assert loaded["ensemble_accuracy_pct"] is None

    def test_missing_ensemble_metrics_returns_unavailable(self, tmp_path):
        metrics_file = tmp_path / "no_ensemble.json"
        metrics_file.write_text(
            json.dumps({"xgboost": {"accuracy": 0.762}, "accuracy": 0.764}),
            encoding="utf-8",
        )
        loaded = load_model_metrics(str(metrics_file))
        assert loaded["available"] is False
        assert loaded["ensemble_accuracy_pct"] is None

    @pytest.mark.parametrize("bad_acc", [-0.1, 1.5, "0.764", True, False, None])
    def test_out_of_range_and_invalid_accuracy_rejected(self, tmp_path, bad_acc):
        metrics_file = tmp_path / "bad.json"
        metrics_file.write_text(json.dumps({"ensemble": {"accuracy": bad_acc}}), encoding="utf-8")
        loaded = load_model_metrics(str(metrics_file))
        assert loaded["available"] is False
        assert loaded["ensemble_accuracy_pct"] is None

    def test_zero_accuracy_is_valid(self, tmp_path):
        metrics_file = tmp_path / "zero.json"
        metrics_file.write_text(
            json.dumps({"ensemble": {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0, "roc_auc": 0.5}}),
            encoding="utf-8",
        )
        loaded = load_model_metrics(str(metrics_file))
        assert loaded["available"] is True
        assert loaded["ensemble_accuracy"] == 0.0
        assert loaded["ensemble_accuracy_pct"] == 0.0
        assert loaded["accuracy_label"] == LABEL_LATEST_EVAL

    def test_text_report_migration_marks_unverified(self, tmp_path):
        report_file = tmp_path / "model_evaluation.txt"
        out_json = tmp_path / "migrated_metrics.json"
        report_file.write_text(SAMPLE_EVAL_REPORT, encoding="utf-8")

        parsed = parse_evaluation_report(str(report_file))
        assert parsed is not None
        assert parsed["xgboost"]["accuracy"] == pytest.approx(0.7620)
        assert parsed["lightgbm"]["accuracy"] == pytest.approx(0.7570)
        assert parsed["ensemble"]["accuracy"] == pytest.approx(0.7640)
        assert parsed["test_sample_count"] == 1000
        assert parsed["verified_active_model"] is False
        assert parsed["model_sha256"] is None

        migrated = migrate_evaluation_report(str(report_file), str(out_json))
        assert migrated is not None
        assert out_json.is_file()

        loaded = load_model_metrics(str(out_json))
        assert loaded["available"] is True
        assert loaded["status"] == "unverified"
        assert loaded["verified_active_model"] is False
        assert loaded["accuracy_label"] == LABEL_LATEST_EVAL
        assert loaded["ensemble_accuracy_pct"] == 76.4

    def test_fallback_to_text_report_when_json_missing(self, tmp_path):
        report_file = tmp_path / "model_evaluation.txt"
        report_file.write_text(SAMPLE_EVAL_REPORT, encoding="utf-8")

        loaded = load_model_metrics(
            metrics_path=str(tmp_path / "missing.json"),
            evaluation_report_path=str(report_file),
        )
        assert loaded["available"] is True
        assert loaded["status"] == "unverified"
        assert loaded["source"] == "model_evaluation_txt"
        assert loaded["accuracy_label"] == LABEL_LATEST_EVAL
        assert loaded["ensemble_accuracy_pct"] == 76.4


class TestPredictionStatsMetricsAPI:
    """API integration tests for /api/prediction-stats and /api/model-info."""

    def test_prediction_stats_returns_percentage_and_verified_label(self, api_client, tmp_path):
        client, headers = api_client
        model_file = tmp_path / "ensemble_model.pkl"
        model_file.write_bytes(b"active-model-bytes")
        metrics_file = tmp_path / "metrics.json"
        metrics_file.write_text(
            json.dumps(build_metrics_payload(_sample_results(ens_acc=0.7640), 4000, 1000, str(model_file))),
            encoding="utf-8",
        )
        client.application.config["MODEL_PATH"] = str(model_file)
        client.application.config["METRICS_PATH"] = str(metrics_file)

        resp = client.get("/api/prediction-stats", headers=headers)
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["model_accuracy"] == 76.4
        assert data["model_accuracy_label"] == LABEL_VERIFIED
        assert data["model_metrics_status"] == "verified"
        assert data["model_accuracy_verified"] is True

    def test_prediction_stats_corrupt_json_returns_null_not_500(self, api_client, tmp_path):
        client, headers = api_client
        bad_file = tmp_path / "metrics.json"
        bad_file.write_text("{corrupt", encoding="utf-8")
        client.application.config["METRICS_PATH"] = str(bad_file)

        resp = client.get("/api/prediction-stats", headers=headers)
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["model_accuracy"] is None
        assert data["model_metrics_status"] == "unavailable"
        assert data["model_accuracy_verified"] is False

    def test_prediction_stats_stale_model_returns_null(self, api_client, tmp_path):
        client, headers = api_client
        model_file = tmp_path / "ensemble_model.pkl"
        model_file.write_bytes(b"old-model")
        metrics_file = tmp_path / "metrics.json"
        metrics_file.write_text(
            json.dumps(build_metrics_payload(_sample_results(ens_acc=0.7640), 4000, 1000, str(model_file))),
            encoding="utf-8",
        )
        # Replace active model without regenerating metrics
        model_file.write_bytes(b"new-replaced-model")
        client.application.config["MODEL_PATH"] = str(model_file)
        client.application.config["METRICS_PATH"] = str(metrics_file)

        resp = client.get("/api/prediction-stats", headers=headers)
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["model_accuracy"] is None
        assert data["model_metrics_status"] == "stale"

    def test_prediction_stats_zero_accuracy_returned_as_zero(self, api_client, tmp_path):
        client, headers = api_client
        metrics_file = tmp_path / "metrics.json"
        metrics_file.write_text(json.dumps({"ensemble": {"accuracy": 0.0}}), encoding="utf-8")
        client.application.config["METRICS_PATH"] = str(metrics_file)

        resp = client.get("/api/prediction-stats", headers=headers)
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["model_accuracy"] == 0.0
        assert data["model_accuracy"] is not None

    def test_prediction_stats_db_failure_still_loads_metrics_independently(self, api_client, tmp_path, monkeypatch):
        client, headers = api_client
        metrics_file = tmp_path / "metrics.json"
        metrics_file.write_text(json.dumps({"ensemble": {"accuracy": 0.764}}), encoding="utf-8")
        client.application.config["METRICS_PATH"] = str(metrics_file)

        import database
        monkeypatch.setattr(database, "get_prediction_stats", lambda _db: (_ for _ in ()).throw(RuntimeError("DB down")))

        resp = client.get("/api/prediction-stats", headers=headers)
        assert resp.status_code == 500
        data = json.loads(resp.data)
        assert data["status"] == "error"
        assert data["model_accuracy"] == 76.4
        assert data["model_accuracy_label"] == LABEL_LATEST_EVAL
