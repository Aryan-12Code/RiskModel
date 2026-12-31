"""
SHAP Explainability Module for Financial Risk Assessment.

Provides functions to explain individual predictions, generate SHAP
summary / waterfall / dependence plots, and extract raw SHAP values.
"""

import os
import logging
from functools import lru_cache
from pathlib import Path
from threading import RLock

import joblib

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


TOLERANCE = 1e-5
ROOT = Path(__file__).resolve().parents[1]


def _matrix(x):
    arr = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or not arr.size or not np.isfinite(arr).all():
        raise ValueError("Expected a finite, nonempty feature matrix")
    return arr


def _background(preprocessor):
    """Use training-only rows, never the request, test split or SMOTE output."""
    if hasattr(preprocessor, "shap_background_"):
        return _matrix(preprocessor.shap_background_)

    # Legacy preprocessor: reproduce the repository split without refitting.
    from sklearn.model_selection import train_test_split
    from src.data_preprocessing import TARGET_COL, _engineer_features, sample_background

    df = _engineer_features(pd.read_csv(ROOT / "data/sample_credit_data.csv"))
    train, _ = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET_COL])
    transformed = _matrix(preprocessor.transform(train[list(preprocessor.feature_names_in_)]))
    # Reject an incompatible split. Matching moments are not proof of provenance.
    numeric = transformed[:, preprocessor.output_indices_["num"]]
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    if (not np.allclose(numeric.mean(0), 0, atol=1e-7)
            or not np.allclose(numeric.var(0), (scaler.var_ > 0).astype(float), atol=1e-7)):
        raise ValueError("Cannot reproduce training background with this preprocessor")
    return sample_background(transformed)


def _positive(values, base, shape):
    """Normalize supported binary TreeExplainer conventions without flattening features."""
    if isinstance(values, shap.Explanation):
        values = values.values
    if isinstance(values, list):
        if len(values) != 2:
            raise ValueError("Unexpected class count")
        values = values[1]
    v = np.asarray(values, dtype=float)
    if v.shape == (*shape, 2):
        v = v[:, :, 1]
    b = np.asarray(base, dtype=float).reshape(-1)
    if v.shape != shape or b.size not in (1, 2) or not np.isfinite(v).all():
        raise ValueError("Invalid SHAP dimensions or values")
    return v, float(b[-1])


def verify(values, base, probabilities):
    p = np.asarray(probabilities, dtype=float)
    reconstructed = base + values.sum(axis=1)
    if (not 0 <= base <= 1 or p.shape != reconstructed.shape
            or not np.all((0 <= p) & (p <= 1))
            or not np.allclose(reconstructed, p, rtol=0, atol=TOLERANCE)):
        raise ValueError("SHAP probability reconstruction failed")


@lru_cache(maxsize=2)
def _explainers(model, preprocessor):
    # The app loads immutable fitted objects once per worker. New objects get a new cache entry.
    background = _background(preprocessor)
    if background.shape[1] != model.n_features_in_ or len(background) > 100:
        raise ValueError("Incompatible background")
    trees = []
    for estimator in model.estimators_:
        if not np.array_equal(estimator.classes_, [0, 1]):
            raise ValueError("Expected binary classification with default at index 1")
        tree = shap.TreeExplainer(estimator, data=background, model_output="probability",
                                  feature_perturbation="interventional")
        expected = float(estimator.predict_proba(background)[:, 1].mean(dtype=float))
        trees.append((tree, expected))
    return trees, RLock()


@lru_cache(maxsize=1)
def _default_preprocessor(path, modified):
    return joblib.load(path)


def compute_ensemble_shap(ensemble, X, *, preprocessor=None, return_base=False):
    """Explain P(default) by linearity of interventional SHAP on a shared background."""
    if not isinstance(ensemble, VotingClassifier):
        raise TypeError("Expected a fitted VotingClassifier")
    if ensemble.voting != "soft" or not np.array_equal(ensemble.classes_, [0, 1]):
        raise ValueError("Expected binary soft voting")
    if preprocessor is None:
        path = ROOT / "models/preprocessor.pkl"
        preprocessor = _default_preprocessor(path, path.stat().st_mtime_ns)
    x = _matrix(X)
    if x.shape[1] != ensemble.n_features_in_:
        raise ValueError("Feature count mismatch")
    weights = np.ones(len(ensemble.estimators_))
    if ensemble.weights is not None:
        weights = np.array([w for w, (_, est) in zip(ensemble.weights, ensemble.estimators)
                            if est != "drop"], dtype=float)
    if (weights.shape != (len(ensemble.estimators_),) or not np.isfinite(weights).all()
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("Invalid voting weights")
    trees, lock = _explainers(ensemble, preprocessor)
    parts, bases = [], []
    with lock:
        for estimator, (tree, expected) in zip(ensemble.estimators_, trees, strict=True):
            v, b = _positive(tree.shap_values(x), tree.expected_value, x.shape)
            if not np.isclose(b, expected, rtol=0, atol=TOLERANCE):
                raise ValueError("Unexpected background probability")
            verify(v, b, estimator.predict_proba(x)[:, 1])
            parts.append(v)
            bases.append(b)
    values = np.average(parts, axis=0, weights=weights)
    base = float(np.average(bases, weights=weights))
    verify(values, base, ensemble.predict_proba(x)[:, 1])
    return (values, base) if return_base else values


def group_features(preprocessor, values):
    """Sum signed one-hot terms for display. Keep technical API keys unchanged."""
    names = preprocessor.get_feature_names_out()
    if len(names) != len(values) or len(set(names)) != len(names):
        raise ValueError("Feature names mismatch")
    keys = [str(n).removeprefix("num__") for n in names]
    encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    columns = next(cols for name, _, cols in preprocessor.transformers_ if name == "cat")
    grouped = [col for col, cats in zip(columns, encoder.categories_, strict=True) for _ in cats]
    cat = preprocessor.output_indices_["cat"]
    if encoder.drop is not None or len(grouped) != cat.stop - cat.start:
        raise ValueError("Unsupported categorical encoding")
    keys[cat] = grouped
    result = {}
    for key, value in zip(keys, values, strict=True):
        result[key] = result.get(key, 0.0) + float(value)
    return result


def get_shap_values(model, X, *, preprocessor=None):
    return compute_ensemble_shap(model, X, preprocessor=preprocessor)


def explain_prediction(model, X_single, feature_names, *, preprocessor=None):
    values = get_shap_values(model, X_single, preprocessor=preprocessor)
    if values.shape != (1, len(feature_names)) or len(set(feature_names)) != len(feature_names):
        raise ValueError("Expected one applicant and unique matching feature names")
    return dict(sorted(zip(feature_names, values[0]), key=lambda item: -abs(item[1])))


def generate_shap_plots(
    model,
    X_test: np.ndarray,
    feature_names: list[str],
    output_dir: str = "static/shap",
    max_display: int = 15,
    *, preprocessor=None,
) -> None:
    """Generate and save SHAP summary, waterfall, and dependence plots
    using the ensemble probability contributions.

    Args:
        model: Fitted VotingClassifier ensemble model.
        X_test: Test feature matrix.
        feature_names: List of feature names.
        output_dir: Directory to write PNG files.
        max_display: Max features shown per plot.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info("Generating SHAP plots → %s", output_dir)

    # Compute SHAP values as ensemble probability contributions
    sv, base = compute_ensemble_shap(model, X_test, preprocessor=preprocessor, return_base=True)

    # --- Summary (bee-swarm) plot ---
    plt.figure(figsize=(12, 8))
    shap.summary_plot(sv, X_test, feature_names=feature_names,
                      max_display=max_display, show=False)
    plt.title("SHAP Summary (ensemble probability contributions)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_summary.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_summary.png")

    # --- Bar summary plot ---
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_test, feature_names=feature_names,
                      plot_type="bar", max_display=max_display, show=False)
    plt.title("SHAP Feature Importance (ensemble probability contributions)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_bar.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_bar.png")

    # --- Waterfall plot for the first test sample ---
    explanation = shap.Explanation(
        values=sv[0],
        base_values=base,
        data=X_test[0] if isinstance(X_test, np.ndarray) else np.asarray(X_test)[0],
        feature_names=feature_names,
    )
    plt.figure(figsize=(10, 8))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    plt.title("SHAP Waterfall (ensemble probability contributions)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_waterfall.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_waterfall.png")

    # --- Dependence plot for the top feature ---
    mean_abs_shap = np.abs(sv).mean(axis=0)
    top_idx = int(np.argmax(mean_abs_shap))
    plt.figure(figsize=(8, 6))
    shap.dependence_plot(top_idx, sv, X_test, feature_names=feature_names, show=False)
    plt.title(f"SHAP Dependence: {feature_names[top_idx]} (ensemble probability contributions)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_dependence_top.png"), dpi=150)
    plt.close()
    logger.info("Saved shap_dependence_top.png")

    logger.info("All SHAP plots generated successfully")


# ---------------------------------------------------------------------------
# Standalone execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
    DATA_PATH = os.path.join(PROJECT_ROOT, "data", "sample_credit_data.csv")

    # Load model
    model_path = os.path.join(MODELS_DIR, "ensemble_model.pkl")
    if not os.path.exists(model_path):
        logger.error("Model not found at %s — run model_training.py first", model_path)
        raise SystemExit(1)

    model = joblib.load(model_path)
    preprocessor = joblib.load(ROOT / "models/preprocessor.pkl")
    from src.data_preprocessing import _engineer_features, TARGET_COL
    from sklearn.model_selection import train_test_split
    df = _engineer_features(pd.read_csv(DATA_PATH))
    _, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET_COL])
    generate_shap_plots(model, preprocessor.transform(test),
                        list(preprocessor.get_feature_names_out()), preprocessor=preprocessor)
