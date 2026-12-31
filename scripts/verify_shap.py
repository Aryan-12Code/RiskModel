"""Read-only probability SHAP check for locally saved RiskModel artifacts.

Run from the project root with python -m scripts.verify_shap.
"""
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_preprocessing import TARGET_COL, _engineer_features
from src.explainability import ROOT, compute_ensemble_shap, group_features


def main():
    model = joblib.load(ROOT / "models/ensemble_model.pkl")
    pre = joblib.load(ROOT / "models/preprocessor.pkl")
    df = _engineer_features(pd.read_csv(ROOT / "data/sample_credit_data.csv"))
    _, test = train_test_split(df, test_size=.2, stratify=df[TARGET_COL], random_state=42)
    x = pre.transform(test[list(pre.feature_names_in_)].iloc[:50])
    probabilities = model.predict_proba(x)[:, 1]
    errors, times = [], []
    for row, probability in zip(x, probabilities, strict=True):
        start = perf_counter()
        values, base = compute_ensemble_shap(model, row, preprocessor=pre, return_base=True)
        groups = group_features(pre, values[0])
        times.append((perf_counter() - start) * 1000)
        errors.append(abs(base + sum(groups.values()) - probability))
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-5)
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], probabilities, rtol=0, atol=1e-10)
    print(f"{len(errors)} rows | mean error {np.mean(errors):.3g} | max error {max(errors):.3g}")
    print(f"Explanation ms | first {times[0]:.1f} | warm median {np.median(times[1:]):.1f}"
          f" | warm p95 {np.percentile(times[1:], 95):.1f}")


if __name__ == "__main__":
    main()
