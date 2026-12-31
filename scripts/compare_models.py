"""Compare saved RiskModel classifiers on the same reconstructed test split.

Run python -m scripts.compare_models [--json] from the project root.
No fitting, threshold optimization, database writes or deployment changes.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.data_preprocessing import TARGET_COL, _engineer_features, sample_background

ROOT = Path(__file__).resolve().parents[1]
FILES = {"XGBoost": "xgboost_model", "LightGBM": "lightgbm_model", "Ensemble": "ensemble_model"}


def summarize(y, scores, labels):
    """Class 1 is default. Keep model.predict labels distinct from dashboard bands."""
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, labels)),
        "precision": float(precision_score(y, labels, zero_division=0)),
        "recall": float(recall_score(y, labels, zero_division=0)),
        "f1": float(f1_score(y, labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def paired_auc_gap(y, first, second, repeats=2000):
    """Paired stratified bootstrap of first minus second, conditional on fitted models."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n, m = len(pos), len(neg)
    if not n or not m:
        raise ValueError("Both classes are required")
    rng = np.random.default_rng(42)
    gaps = []
    for _ in range(repeats):
        # Both classifiers see the same resampled cases, positives first.
        idx = np.r_[rng.choice(pos, n), rng.choice(neg, m)]
        ranks = rankdata(np.stack([first[idx], second[idx]]), axis=1, method="average")
        a, b = ranks[:, :n].sum(axis=1)
        gaps.append((a - b) / (n * m))
    return {
        "gap": float(roc_auc_score(y, first) - roc_auc_score(y, second)),
        "interval_95": np.percentile(gaps, [2.5, 97.5]).tolist(),
        "resamples": repeats,
    }


def compare(root=ROOT):
    pre = joblib.load(root / "models/preprocessor.pkl")
    df = _engineer_features(pd.read_csv(root / "data/sample_credit_data.csv"))
    train, test = train_test_split(df, stratify=df[TARGET_COL], test_size=.2, random_state=42)
    columns = list(pre.feature_names_in_)
    x = pre.transform(test[columns])
    y = test[TARGET_COL].to_numpy()
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected binary default labels 0 and 1")
    if hasattr(pre, "shap_background_"):
        reference = sample_background(pre.transform(train[columns]))
        if not np.allclose(reference, pre.shap_background_, rtol=0, atol=1e-7):
            raise ValueError("Training reference differs from this dataset and split")
    rows, scores, bands = {}, {}, {}
    for name, stem in FILES.items():
        model = joblib.load(root / "models" / (stem + ".pkl"))
        if not np.array_equal(model.classes_, [0, 1]):
            raise ValueError(f"Unexpected classes for {name}")
        s = model.predict_proba(x)[:, 1]
        if not np.all((s >= 0) & (s <= 1)):
            raise ValueError(f"Invalid probability from {name}")
        scores[name] = s
        rows[name] = summarize(y, s, model.predict(x))
        bands[name] = {str(t): summarize(y, s, s >= t) for t in (.30, .60)}
    return {
        "test_rows": len(y), "defaults": int(y.sum()),
        "split": "Reconstructed stratified 20% split, seed 42. Artifact provenance unverified.",
        "always_non_default": summarize(y, np.zeros(len(y)), np.zeros(len(y))),
        "models": rows, "flags_at_or_above": bands,
        "lightgbm_minus_ensemble_auc": paired_auc_gap(y, scores["LightGBM"], scores["Ensemble"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable results")
    args = parser.parse_args()
    report = compare()
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(report["split"])
    print(f'{report["test_rows"]} rows, {report["defaults"]} defaults. Binary labels from predict().')
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier"]
    print("Model          " + " ".join(f"{k:>9}" for k in keys) + "    TN   FP   FN   TP")
    for name, stats in {**report["models"], "Always 0": report["always_non_default"]}.items():
        print(f"{name:14} " + " ".join(f"{stats[k]:9.4f}" for k in keys)
              + " " + "".join(f"{stats[k]:5d}" for k in ("tn", "fp", "fn", "tp")))
    gap = report["lightgbm_minus_ensemble_auc"]
    lo, hi = gap["interval_95"]
    print(f'LightGBM minus Ensemble AUC {gap["gap"]:+.4f}, paired 95% interval [{lo:+.4f}, {hi:+.4f}]')
    for name, bands in report["flags_at_or_above"].items():
        for t, stats in bands.items():
            print(f'{name} >= {t}: {stats["tp"]} defaults detected, {stats["fn"]} missed, '
                  f'{stats["fp"]} false alarms')


if __name__ == "__main__":
    main()
