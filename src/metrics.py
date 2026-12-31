"""
Reusable model evaluation metrics loading, validation, and migration helpers.

Associates evaluation metrics with the saved ensemble model artifact using a
SHA-256 digest so stale metrics are never silently presented as active-model
performance. Supports migrating legacy ``model_evaluation.txt`` reports without
retraining, marking unverified reports as latest recorded evaluations.
"""

from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import logging
import math
import os
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

LABEL_VERIFIED = "Test Accuracy"
LABEL_LATEST_EVAL = "Latest Evaluation Accuracy"

_UNIT_METRIC_KEYS = ("accuracy", "precision", "recall", "f1_score", "f1", "roc_auc", "cv_roc_auc")
_REPORT_METRIC_MAP = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1_score": "f1_score",
    "f1 score": "f1_score",
    "f1": "f1_score",
    "roc_auc": "roc_auc",
    "roc auc": "roc_auc",
    "cv_roc_auc": "cv_roc_auc",
}


def compute_file_sha256(path: Optional[str]) -> Optional[str]:
    """Return the SHA-256 hex digest of a file, or None if unavailable."""
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
    except OSError as exc:
        logger.warning("Unable to hash file %s: %s", path, exc)
        return None
    return digest.hexdigest()


def is_valid_unit_metric(value: Any) -> bool:
    """Return True iff value is a finite number (not bool) in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return math.isfinite(fval) and 0.0 <= fval <= 1.0


def accuracy_to_percentage(accuracy: Any) -> Optional[float]:
    """
    Convert a validated [0, 1] accuracy value to a one-decimal percentage.

    Uses Decimal with ROUND_HALF_UP so exact decimal halves (e.g. 0.8235)
    round deterministically (82.4) without IEEE-754 binary float drift.
    """
    if not is_valid_unit_metric(accuracy):
        return None
    pct = (Decimal(str(accuracy)) * Decimal("100")).quantize(
        Decimal("0.1"), rounding=ROUND_HALF_UP
    )
    return float(pct)


def _format_model_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a single model's evaluation metrics dictionary."""
    f1_val = metrics.get("f1_score", metrics.get("f1"))
    entry: Dict[str, Any] = {
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": f1_val,
        "f1_score": f1_val,
        "roc_auc": metrics.get("roc_auc"),
    }
    if "cv_roc_auc" in metrics:
        entry["cv_roc_auc"] = metrics.get("cv_roc_auc")
    return entry


def build_metrics_payload(
    results: Dict[str, Dict[str, Any]],
    n_train: Optional[int],
    n_test: Optional[int],
    model_path: Optional[str] = None,
    model_sha256: Optional[str] = None,
    model_version: Optional[str] = None,
    evaluation_timestamp: Optional[str] = None,
    source: str = "training_pipeline",
    verified_active_model: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build a structured, machine-readable evaluation metrics JSON payload."""
    if model_sha256 is None and model_path is not None:
        model_sha256 = compute_file_sha256(model_path)

    if model_version is None and model_sha256:
        model_version = f"ensemble-{model_sha256[:12]}"

    if evaluation_timestamp is None:
        evaluation_timestamp = datetime.now(timezone.utc).isoformat()

    if verified_active_model is None:
        verified_active_model = bool(model_sha256)

    xgb_entry = _format_model_metrics(results["XGBoost"])
    lgb_entry = _format_model_metrics(results["LightGBM"])
    ens_entry = _format_model_metrics(results["Ensemble"])

    payload: Dict[str, Any] = {
        "xgboost": xgb_entry,
        "lightgbm": lgb_entry,
        "ensemble": ens_entry,
        "accuracy": ens_entry["accuracy"],
        "roc_auc": ens_entry["roc_auc"],
        "f1": ens_entry["f1"],
        "f1_score": ens_entry["f1_score"],
        "precision": ens_entry["precision"],
        "recall": ens_entry["recall"],
        "n_train": int(n_train) if n_train is not None else None,
        "n_test": int(n_test) if n_test is not None else None,
        "test_sample_count": int(n_test) if n_test is not None else None,
        "trained_at": evaluation_timestamp,
        "evaluation_timestamp": evaluation_timestamp,
        "model_version": model_version,
        "model_id": model_version,
        "model_sha256": model_sha256,
        "source": source,
        "verified_active_model": verified_active_model,
    }
    if "cv_roc_auc" in ens_entry:
        payload["cv_roc_auc"] = ens_entry["cv_roc_auc"]
    return payload


def parse_evaluation_report(report_path: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Parse an existing ``model_evaluation.txt`` report into structured metrics.

    Supports both ``train_model.py`` format (``Model: XGBoost``) and standalone
    ``src/model_training.py`` format (``--- XGBoost ---``).

    Migrated metrics cannot be cryptographically verified against the active
    model file, so ``verified_active_model`` is always ``False``.
    """
    if not report_path or not os.path.isfile(report_path):
        return None

    try:
        with open(report_path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        mtime = os.path.getmtime(report_path)
    except OSError as exc:
        logger.warning("Failed to read evaluation report %s: %s", report_path, exc)
        return None

    header_re = re.compile(
        r"^(?:Model:\s*(XGBoost|LightGBM|Ensemble)|---\s*(XGBoost|LightGBM|Ensemble)\s*---)\s*$",
        re.IGNORECASE,
    )
    kv_re = re.compile(
        r"^\s*(accuracy|precision|recall|f1_score|f1 score|f1|roc_auc|roc auc|cv_roc_auc)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
        re.IGNORECASE,
    )
    support_re = re.compile(r"^\s*accuracy\s+[0-9]+(?:\.[0-9]+)?\s+([0-9]+)\s*$", re.IGNORECASE)

    sections: Dict[str, Dict[str, float]] = {}
    current_model: Optional[str] = None
    test_sample_count: Optional[int] = None

    for line in text.splitlines():
        header_match = header_re.match(line.strip())
        if header_match:
            raw_name = header_match.group(1) or header_match.group(2)
            current_model = raw_name.strip().lower()
            sections.setdefault(current_model, {})
            continue

        if current_model is None:
            continue

        kv_match = kv_re.match(line)
        if kv_match:
            key = _REPORT_METRIC_MAP[kv_match.group(1).strip().lower()]
            val = float(kv_match.group(2))
            if not is_valid_unit_metric(val):
                logger.warning(
                    "Ignoring out-of-range metric %s=%s for %s in %s",
                    key, val, current_model, report_path,
                )
                return None
            sections[current_model][key] = val
            continue

        if test_sample_count is None:
            sup_match = support_re.match(line)
            if sup_match:
                test_sample_count = int(sup_match.group(1))

    if "ensemble" not in sections or "accuracy" not in sections["ensemble"]:
        return None

    eval_ts = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
    results = {}
    for model_key, display_name in (
        ("xgboost", "XGBoost"),
        ("lightgbm", "LightGBM"),
        ("ensemble", "Ensemble"),
    ):
        results[display_name] = sections.get(model_key, {})

    return build_metrics_payload(
        results=results,
        n_train=None,
        n_test=test_sample_count,
        model_sha256=None,
        model_version=None,
        evaluation_timestamp=eval_ts,
        source="model_evaluation_txt_migration",
        verified_active_model=False,
    )


def migrate_evaluation_report(
    report_path: str,
    output_path: str,
) -> Optional[Dict[str, Any]]:
    """Migrate an existing text evaluation report to a structured JSON artifact."""
    payload = parse_evaluation_report(report_path)
    if payload is None:
        return None

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def _unavailable_result(error: str, status: str = "unavailable") -> Dict[str, Any]:
    """Build a consistent unavailable/stale metrics loader response."""
    return {
        "available": False,
        "status": status,
        "metrics": None,
        "ensemble_accuracy": None,
        "ensemble_accuracy_pct": None,
        "accuracy_label": None,
        "verified_active_model": False,
        "source": None,
        "error": error,
    }


def _validate_ensemble_metrics(metrics_data: Any) -> Optional[str]:
    """Return an error message if metrics_data lacks valid ensemble metrics."""
    if not isinstance(metrics_data, dict):
        return "Metrics payload must be a JSON object"

    ensemble = metrics_data.get("ensemble")
    if not isinstance(ensemble, dict):
        return "Missing ensemble metrics section"

    if "accuracy" not in ensemble:
        return "Missing ensemble accuracy"

    if not is_valid_unit_metric(ensemble["accuracy"]):
        return "Ensemble accuracy is missing or out of [0, 1] range"

    for key in _UNIT_METRIC_KEYS:
        if key in ensemble and ensemble[key] is not None:
            if not is_valid_unit_metric(ensemble[key]):
                return f"Ensemble metric '{key}' is out of [0, 1] range"

    return None


def load_model_metrics(
    metrics_path: Optional[str],
    model_path: Optional[str] = None,
    evaluation_report_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load and validate genuine ensemble evaluation metrics.

    Returns a dictionary containing:
        - ``available`` (bool)
        - ``status`` (``"verified"`` | ``"unverified"`` | ``"stale"`` | ``"unavailable"``)
        - ``metrics`` (dict | None)
        - ``ensemble_accuracy`` (float in [0, 1] | None)
        - ``ensemble_accuracy_pct`` (float in [0, 100] rounded to 1 decimal | None)
        - ``accuracy_label`` (``"Test Accuracy"`` | ``"Latest Evaluation Accuracy"`` | None)
        - ``verified_active_model`` (bool)
        - ``source`` (``"metrics_json"`` | ``"model_evaluation_txt"`` | None)
        - ``error`` (str | None)
    """
    if metrics_path and os.path.isfile(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as fh:
                metrics_data = json.load(fh)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to load metrics JSON from %s: %s", metrics_path, exc)
            return _unavailable_result(f"Failed to parse metrics file: {exc}")

        validation_error = _validate_ensemble_metrics(metrics_data)
        if validation_error:
            logger.warning("Invalid metrics in %s: %s", metrics_path, validation_error)
            return _unavailable_result(validation_error)

        recorded_sha = metrics_data.get("model_sha256")
        active_sha = compute_file_sha256(model_path) if model_path else None

        if recorded_sha and active_sha:
            if recorded_sha != active_sha:
                logger.warning(
                    "Stale metrics detected in %s: recorded model_sha256=%s != active=%s",
                    metrics_path, recorded_sha, active_sha,
                )
                return _unavailable_result(
                    "Metrics do not match the active ensemble model",
                    status="stale",
                )
            status = "verified"
            verified = True
            label = LABEL_VERIFIED
        else:
            status = "unverified"
            verified = False
            label = LABEL_LATEST_EVAL

        ens_acc = float(metrics_data["ensemble"]["accuracy"])
        return {
            "available": True,
            "status": status,
            "metrics": metrics_data,
            "ensemble_accuracy": ens_acc,
            "ensemble_accuracy_pct": accuracy_to_percentage(ens_acc),
            "accuracy_label": label,
            "verified_active_model": verified,
            "source": "metrics_json",
            "error": None,
        }

    # Fallback migration from existing text evaluation report (never verified active model)
    if evaluation_report_path and os.path.isfile(evaluation_report_path):
        migrated = parse_evaluation_report(evaluation_report_path)
        if migrated is not None:
            validation_error = _validate_ensemble_metrics(migrated)
            if not validation_error:
                ens_acc = float(migrated["ensemble"]["accuracy"])
                return {
                    "available": True,
                    "status": "unverified",
                    "metrics": migrated,
                    "ensemble_accuracy": ens_acc,
                    "ensemble_accuracy_pct": accuracy_to_percentage(ens_acc),
                    "accuracy_label": LABEL_LATEST_EVAL,
                    "verified_active_model": False,
                    "source": "model_evaluation_txt",
                    "error": None,
                }

    return _unavailable_result("Metrics file not found")
