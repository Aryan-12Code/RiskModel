"""
API routes blueprint for the RiskModel application.

Provides endpoints for single and batch predictions, model metadata,
and SHAP explainability summaries.
"""

import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, request

from api.validators import validate_prediction_input
from auth import token_required
from database import log_prediction
from src.metrics import load_model_metrics

logger = logging.getLogger(__name__)

SAVE_ERROR_MESSAGE = "Prediction generated successfully but could not be saved."

api_bp = Blueprint('api', __name__, url_prefix='/api')

# ---------------------------------------------------------------------------
# Lazy-loaded singletons for the ML artefacts
# ---------------------------------------------------------------------------
_model = None
_preprocessor = None


def _load_model():
    """Load the ensemble model from disk (once)."""
    global _model
    if _model is not None:
        return _model
    model_path = current_app.config['MODEL_PATH']
    if not os.path.isfile(model_path):
        logger.warning("Model file not found: %s", model_path)
        return None
    import joblib
    _model = joblib.load(model_path)
    logger.info("Loaded model from %s", model_path)
    return _model


def _load_preprocessor():
    """Load the preprocessing pipeline from disk (once)."""
    global _preprocessor
    if _preprocessor is not None:
        return _preprocessor
    pp_path = current_app.config['PREPROCESSOR_PATH']
    if not os.path.isfile(pp_path):
        logger.warning("Preprocessor file not found: %s", pp_path)
        return None
    import joblib
    _preprocessor = joblib.load(pp_path)
    logger.info("Loaded preprocessor from %s", pp_path)
    return _preprocessor


def _classify_risk(probability: float) -> str:
    """Map a default probability to a risk level string."""
    if probability < 0.3:
        return "low"
    elif probability < 0.6:
        return "medium"
    return "high"


def _predict_single(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run a single prediction and return the result dictionary.

    Args:
        data: Validated applicant feature dictionary.

    Returns:
        Dict with risk_score, risk_level, shap_available, shap_explanation
        (weighted probability SHAP contributions), and optional shap_error.

    Raises:
        RuntimeError: If the model or preprocessor is not available.
    """
    model = _load_model()
    preprocessor = _load_preprocessor()

    if model is None or preprocessor is None:
        raise RuntimeError("Model not loaded")

    from src.data_preprocessing import _engineer_features
    df = pd.DataFrame([data])
    df = _engineer_features(df)
    X_transformed = preprocessor.transform(df)

    probabilities = model.predict_proba(X_transformed)[0]
    risk_score = float(probabilities[1])  # probability of default (class 1)
    risk_level = _classify_risk(risk_score)

    result = {
        "risk_score": risk_score, "risk_level": risk_level,
        "shap_available": False, "shap_explanation": None, "shap_metadata": None,
        "shap_error": None, "average_of_xgboost_and_lightgbm_shap_values": None,
    }
    try:
        from src.explainability import compute_ensemble_shap, group_features, verify
        rows, base = compute_ensemble_shap(
            model, X_transformed, preprocessor=preprocessor, return_base=True
        )
        verify(rows, base, [risk_score])
        values = rows[0]
        groups = group_features(preprocessor, values)
        verify(np.array([list(groups.values())]), base, [risk_score])
        names = preprocessor.get_feature_names_out()
        explanation = dict(zip(map(str, names), map(float, values), strict=True))
        reconstructed = float(base + values.sum())
        result.update(
            shap_available=True,
            shap_explanation=explanation,
            average_of_xgboost_and_lightgbm_shap_values=explanation,
            shap_metadata={
                "base_value": base, "output_space": "probability", "model_scope": "ensemble",
                "method": "interventional_tree_shap", "approximate": False,
                "background": ("training_sample" if hasattr(preprocessor, "shap_background_")
                               else "reconstructed_split"),
                "reconstructed_probability": reconstructed,
                "additivity_error": abs(reconstructed - risk_score),
                "grouped_contributions": groups,
            },
        )
    except Exception:
        logger.exception("Ensemble probability explanation unavailable")
        result["shap_error"] = "Explanation temporarily unavailable"
    return result


def _history_explanation(result):
    """Version new JSON in the existing column, leaving historical rows untouched."""
    if not result.get("shap_metadata"):
        return result.get("shap_explanation")
    return {"version": 2, "values": result["shap_explanation"], "metadata": result["shap_metadata"]}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@api_bp.route('/predict', methods=['POST'])
@token_required
def predict(current_user: Dict[str, str]):
    """
    Single-applicant prediction endpoint.

    Request JSON:
        A flat object with applicant feature fields.

    Response JSON:
        {
            "status": "success",
            "data": {
                "risk_score": 0.42,
                "risk_level": "medium",
                "shap_available": true,
                "shap_explanation": {...},  # weighted probability SHAP contributions
                "average_of_xgboost_and_lightgbm_shap_values": {...}
            },
            "risk_score": 0.42,
            "risk_level": "medium",
            "shap_available": true,
            "shap_explanation": {...},
            "average_of_xgboost_and_lightgbm_shap_values": {...},
            "message": "Prediction completed"
        }
    """
    body = request.get_json(silent=True)
    if not body:
        return jsonify({"status": "error", "data": None, "message": "Request body must be JSON"}), 400

    try:
        validated = validate_prediction_input(body)
    except ValueError as exc:
        return jsonify({"status": "error", "data": None, "message": str(exc)}), 400

    try:
        result = _predict_single(validated)
    except RuntimeError as exc:
        return jsonify({"status": "error", "data": None, "message": str(exc)}), 503

    # Log to database
    prediction_saved = True
    save_error = None
    try:
        db_path = current_app.config['DATABASE_URI']
        log_prediction(db_path, validated, result["risk_score"],
                       result["risk_level"], _history_explanation(result))
    except Exception as exc:
        logger.error("Failed to log prediction to DB: %s", exc)
        prediction_saved = False
        save_error = SAVE_ERROR_MESSAGE

    result["prediction_saved"] = prediction_saved
    if not prediction_saved:
        result["save_error"] = save_error

    response_payload = {
        "status": "success" if prediction_saved else "partial_success",
        "data": result,
        "risk_score": result["risk_score"],
        "risk_level": result["risk_level"],
        "shap_available": result["shap_available"],
        "shap_metadata": result.get("shap_metadata"),
        "shap_explanation": result.get("shap_explanation"),
        "average_of_xgboost_and_lightgbm_shap_values": result.get("shap_explanation"),
        "prediction_saved": prediction_saved,
        "message": (
            "Prediction completed"
            if prediction_saved
            else "Prediction completed, but failed to save to database"
        ),
    }
    if not result["shap_available"]:
        response_payload["shap_error"] = result.get("shap_error")
    if not prediction_saved:
        response_payload["save_error"] = save_error

    return jsonify(response_payload), 200


@api_bp.route('/batch-predict', methods=['POST'])
@token_required
def batch_predict(current_user: Dict[str, str]):
    """
    Batch prediction endpoint.

    Request JSON:
        A JSON array of applicant objects.

    Response JSON:
        {
            "status": "success",
            "data": [{"risk_score": ..., "risk_level": ..., "shap_explanation": ...}, ...],
            "message": "Batch prediction completed"
        }
    """
    body = request.get_json(silent=True)
    if not body or not isinstance(body, list):
        return jsonify({
            "status": "error",
            "data": None,
            "message": "Request body must be a JSON array",
        }), 400

    if len(body) == 0:
        return jsonify({
            "status": "error",
            "data": None,
            "message": "Array must contain at least one record",
        }), 400

    results = []
    errors = []
    save_failures = 0

    for idx, item in enumerate(body):
        try:
            validated = validate_prediction_input(item)
            result = _predict_single(validated)

            # Log each prediction
            try:
                db_path = current_app.config['DATABASE_URI']
                log_prediction(db_path, validated, result["risk_score"],
                               result["risk_level"], _history_explanation(result))
                result["prediction_saved"] = True
            except Exception as exc:
                logger.error("Failed to log batch prediction %d: %s", idx, exc)
                result["prediction_saved"] = False
                result["save_error"] = SAVE_ERROR_MESSAGE
                save_failures += 1

            results.append(result)

        except ValueError as exc:
            errors.append({"index": idx, "error": str(exc)})
        except RuntimeError as exc:
            return jsonify({"status": "error", "data": None, "message": str(exc)}), 503

    response_data = {"predictions": results}
    if errors:
        response_data["errors"] = errors

    status = "partial_success" if save_failures > 0 else "success"
    message = f"Batch prediction completed: {len(results)} succeeded, {len(errors)} failed"
    if save_failures > 0:
        message += f", {save_failures} failed to save"

    return jsonify({
        "status": status,
        "data": response_data,
        "message": message,
    }), 200


@api_bp.route('/model-info', methods=['GET'])
def model_info():
    """
    Return metadata about the loaded model.

    Response JSON:
        {
            "status": "success",
            "data": {"model_type": ..., "features": [...], "metrics": {...}},
            "message": "Model info retrieved"
        }
    """
    model = _load_model()
    preprocessor = _load_preprocessor()

    if model is None:
        return jsonify({
            "status": "error",
            "data": None,
            "message": "Model not loaded",
        }), 503

    # Gather metadata
    model_type = type(model).__name__

    features = None
    if preprocessor is not None:
        try:
            features = list(preprocessor.get_feature_names_out())
        except AttributeError:
            features = None

    # Read and validate saved metrics via reusable loader
    metrics_result = load_model_metrics(
        metrics_path=current_app.config.get('METRICS_PATH'),
        model_path=current_app.config.get('MODEL_PATH'),
        evaluation_report_path=current_app.config.get('EVALUATION_REPORT_PATH'),
    )
    metrics = metrics_result["metrics"]

    if metrics_result["available"]:
        message = "Model info retrieved"
    else:
        message = f"Model info retrieved; {metrics_result['error'] or 'metrics unavailable'}"
    return jsonify({
        "status": "success",
        "data": {
            "model_type": model_type,
            "features": features,
            "metrics": metrics,
            "metrics_status": metrics_result["status"],
            "accuracy_label": metrics_result["accuracy_label"],
            "verified_active_model": metrics_result["verified_active_model"],
        },
        "model_type": model_type,
        "features": features,
        "metrics": metrics,
        "metrics_status": metrics_result["status"],
        "accuracy_label": metrics_result["accuracy_label"],
        "verified_active_model": metrics_result["verified_active_model"],
        "message": message,
    }), 200


@api_bp.route('/shap-summary', methods=['GET'])
@token_required
def shap_summary(current_user: Dict[str, str]):
    """
    Return the path to the SHAP summary plot image.

    Response JSON:
        {
            "status": "success",
            "data": {"shap_summary_plot": "/static/shap/shap_summary.png"},
            "message": "SHAP summary path retrieved"
        }
    """
    shap_dir = current_app.config['SHAP_DIR']
    summary_path = os.path.join(shap_dir, 'shap_summary.png')

    if not os.path.isfile(summary_path):
        return jsonify({
            "status": "error",
            "data": None,
            "message": "SHAP summary plot not found. Run the explainability pipeline first.",
        }), 404

    # Return a web-accessible relative path
    relative = '/static/shap/shap_summary.png'

    return jsonify({
        "status": "success",
        "data": {"shap_summary_plot": relative},
        "message": "SHAP summary path retrieved",
    }), 200


@api_bp.route('/prediction-history', methods=['GET'])
@token_required
def prediction_history(current_user: Dict[str, str]):
    """Return past predictions from the database."""
    db_path = current_app.config['DATABASE_URI']
    limit = request.args.get('limit', 100, type=int)
    from database import get_prediction_history
    try:
        history = get_prediction_history(db_path, limit)
        return jsonify({
            "status": "success",
            "data": history,
            "message": "Prediction history retrieved"
        }), 200
    except Exception as exc:
        logger.error("Error retrieving prediction history: %s", exc)
        return jsonify({
            "status": "error",
            "data": [],
            "message": str(exc)
        }), 500


@api_bp.route('/prediction-stats', methods=['GET'])
@token_required
def prediction_stats(current_user: Dict[str, str]):
    """Return aggregate prediction statistics and genuine model accuracy for dashboard."""
    # Load model evaluation metrics independently from database queries.
    metrics_result = load_model_metrics(
        metrics_path=current_app.config.get('METRICS_PATH'),
        model_path=current_app.config.get('MODEL_PATH'),
        evaluation_report_path=current_app.config.get('EVALUATION_REPORT_PATH'),
    )
    model_accuracy = metrics_result["ensemble_accuracy_pct"]
    model_accuracy_label = metrics_result["accuracy_label"]
    model_metrics_status = metrics_result["status"]
    model_accuracy_verified = metrics_result["verified_active_model"]

    db_path = current_app.config['DATABASE_URI']
    from database import get_prediction_stats
    try:
        stats = get_prediction_stats(db_path)
    except Exception as exc:
        logger.error("Error retrieving prediction stats: %s", exc)
        return jsonify({
            "status": "error",
            "model_accuracy": model_accuracy,
            "model_accuracy_label": model_accuracy_label,
            "model_metrics_status": model_metrics_status,
            "model_accuracy_verified": model_accuracy_verified,
            "message": str(exc)
        }), 500

    total = stats.get('total_predictions') or 0
    if total > 0:
        avg_score = stats.get('avg_risk_score')
        level_counts = stats.get('risk_level_counts') or {}
        high_cnt = level_counts.get('high', 0)
        high_pct = (high_cnt / total * 100)
    else:
        avg_score = None
        high_pct = None

    return jsonify({
        "status": "success",
        "total_predictions": total,
        "average_risk_score": avg_score,
        "high_risk_percentage": high_pct,
        "model_accuracy": model_accuracy,
        "model_accuracy_label": model_accuracy_label,
        "model_metrics_status": model_metrics_status,
        "model_accuracy_verified": model_accuracy_verified,
        "data": stats,
        "message": "Prediction stats retrieved"
    }), 200

