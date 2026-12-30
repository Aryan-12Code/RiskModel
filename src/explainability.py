"""
SHAP Explainability Module for Financial Risk Assessment.

Provides functions to explain individual predictions, generate SHAP
summary / waterfall / dependence plots, and extract raw SHAP values.
"""

import os
import logging
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
import shap
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/CI environments
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def compute_ensemble_shap(ensemble, X: np.ndarray) -> np.ndarray:
    """Compute average of XGBoost and LightGBM SHAP values for an ensemble.

    Calculates the mean of the TreeExplainer SHAP values (positive class, log-odds)
    of every base estimator in ensemble.estimators_.

    Args:
        ensemble: Fitted VotingClassifier model containing base estimators.
        X: Feature matrix of shape (n_samples, n_features).

    Returns:
        2-D array (n_samples x n_features) of average of XGBoost and LightGBM
        SHAP values (positive class, log-odds).

    Raises:
        TypeError: If ensemble is not a VotingClassifier.
    """
    if not isinstance(ensemble, VotingClassifier):
        raise TypeError(
            f"Expected a VotingClassifier, got {type(ensemble).__name__}"
        )

    if hasattr(X, "ndim") and X.ndim == 1:
        X = X.reshape(1, -1)

    all_sv = []
    for estimator in ensemble.estimators_:
        explainer = shap.TreeExplainer(estimator)
        sv = explainer.shap_values(X)
        # Handle both return shapes of shap for binary LightGBM (list of two arrays or single array)
        if isinstance(sv, list):
            sv = sv[1]
        all_sv.append(np.asarray(sv))

    # Calculate average of XGBoost and LightGBM SHAP values
    mean_sv = np.mean(all_sv, axis=0)
    return mean_sv


def get_shap_values(model, X: np.ndarray) -> np.ndarray:
    """Compute average of XGBoost and LightGBM SHAP values for a dataset using TreeExplainer.

    Args:
        model: Fitted VotingClassifier ensemble model.
        X: Feature matrix.

    Returns:
        SHAP values array of shape (n_samples, n_features) equal to the
        average of XGBoost and LightGBM SHAP values.
    """
    logger.info("Computing SHAP values for %d samples", X.shape[0])
    return compute_ensemble_shap(model, X)


def explain_prediction(
    model,
    X_single: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    """Explain a single prediction by returning per-feature SHAP contributions.

    Args:
        model: Fitted model.
        X_single: Feature vector for one sample (1-D or shape (1, n)).
        feature_names: List of feature names.

    Returns:
        Dictionary of {feature_name: shap_value} sorted by absolute contribution,
        representing the average of XGBoost and LightGBM SHAP values.
    """
    if X_single.ndim == 1:
        X_single = X_single.reshape(1, -1)

    sv = get_shap_values(model, X_single)[0]
    contributions = dict(zip(feature_names, sv))
    sorted_contributions = dict(
        sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    )
    logger.info("Top contributing feature: %s", next(iter(sorted_contributions)))
    return sorted_contributions


def generate_shap_plots(
    model,
    X_test: np.ndarray,
    feature_names: list[str],
    output_dir: str = "static/shap",
    max_display: int = 15,
) -> None:
    """Generate and save SHAP summary, waterfall, and dependence plots
    using the average of XGBoost and LightGBM SHAP values.

    Args:
        model: Fitted VotingClassifier ensemble model.
        X_test: Test feature matrix.
        feature_names: List of feature names.
        output_dir: Directory to write PNG files.
        max_display: Max features shown per plot.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Generating SHAP plots → %s", output_dir)

    # Compute SHAP values as average of XGBoost and LightGBM SHAP values
    sv = compute_ensemble_shap(model, X_test)

    # --- Summary (bee-swarm) plot ---
    plt.figure(figsize=(12, 8))
    shap.summary_plot(sv, X_test, feature_names=feature_names,
                      max_display=max_display, show=False)
    plt.title("SHAP Summary (average of XGBoost and LightGBM SHAP values)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_summary.png")

    # --- Bar summary plot ---
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_test, feature_names=feature_names,
                      plot_type="bar", max_display=max_display, show=False)
    plt.title("SHAP Feature Importance (average of XGBoost and LightGBM SHAP values)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_bar.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_bar.png")

    # --- Waterfall plot for the first test sample ---
    expected_values = []
    for est in model.estimators_:
        expl = shap.TreeExplainer(est)
        ev = expl.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev = ev[1] if len(ev) > 1 else ev[0]
        expected_values.append(float(ev))
    mean_expected_value = float(np.mean(expected_values))

    explanation = shap.Explanation(
        values=sv[0],
        base_values=mean_expected_value,
        data=X_test[0] if isinstance(X_test, np.ndarray) else np.asarray(X_test)[0],
        feature_names=feature_names,
    )
    plt.figure(figsize=(10, 8))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    plt.title("SHAP Waterfall (average of XGBoost and LightGBM SHAP values)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_waterfall.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_waterfall.png")

    # --- Dependence plot for the top feature ---
    mean_abs_shap = np.abs(sv).mean(axis=0)
    top_idx = int(np.argmax(mean_abs_shap))
    plt.figure(figsize=(8, 6))
    shap.dependence_plot(top_idx, sv, X_test, feature_names=feature_names, show=False)
    plt.title(f"SHAP Dependence: {feature_names[top_idx]} (average of XGBoost and LightGBM SHAP values)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_dependence_top.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_dependence_top.png")

    logger.info("All SHAP plots generated successfully")


# ---------------------------------------------------------------------------
# Standalone execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
    DATA_PATH = os.path.join(PROJECT_ROOT, "data", "sample_credit_data.csv")

    # Load model
    model_path = os.path.join(MODELS_DIR, "ensemble_model.pkl")
    if not os.path.exists(model_path):
        logger.error("Model not found at %s — run model_training.py first", model_path)
        raise SystemExit(1)

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info("Loaded model from %s", model_path)

    # Preprocess test data
    from data_preprocessing import load_data, preprocess_data, get_feature_names

    df = load_data(DATA_PATH)
    _, X_test, _, y_test, preprocessor = preprocess_data(df, save_preprocessor=False)
    feature_names = get_feature_names(preprocessor)

    # Generate all plots
    output_dir = os.path.join(PROJECT_ROOT, "static", "shap")
    generate_shap_plots(model, X_test, feature_names, output_dir=output_dir)

    # Explain a single prediction
    sample = X_test[0]
    contributions = explain_prediction(model, sample, feature_names)
    print("\nSingle-sample explanation (top 10 features):")
    for feat, val in list(contributions.items())[:10]:
        print(f"  {feat:>30s}: {val:+.4f}")
