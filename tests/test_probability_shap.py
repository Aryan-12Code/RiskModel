"""Probability explanations must reconstruct the fitted model, including unequal votes."""
import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split

from src.data_preprocessing import _engineer_features, TARGET_COL
from src.explainability import (
    _background, _positive, compute_ensemble_shap, group_features, verify,
)


@pytest.fixture(scope="module")
def fitted():
    model = joblib.load("models/ensemble_model.pkl")
    pre = joblib.load("models/preprocessor.pkl")
    data = _engineer_features(pd.read_csv("data/sample_credit_data.csv"))
    train, test = train_test_split(data, stratify=data[TARGET_COL], random_state=42, test_size=.2)
    columns = list(pre.feature_names_in_)
    return model, pre, pre.transform(train[columns]), pre.transform(test[columns].iloc[:50])


@pytest.mark.parametrize("weights", [None, [3, 1], [0, 1], [1, 0]])
def test_probability_reconstruction(fitted, weights):
    original, pre, train, test = fitted
    model = copy.copy(original)
    model.weights = weights
    reference = model.predict_proba(test)[:, 1]
    values, base = compute_ensemble_shap(model, test, preprocessor=pre, return_base=True)
    background = train[np.random.default_rng(42).choice(len(train), 64, replace=False)]
    np.testing.assert_allclose(_background(pre), background)
    assert base == pytest.approx(model.predict_proba(background)[:, 1].mean(), abs=1e-5)
    np.testing.assert_allclose(base + values.sum(1), reference, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(model.predict_proba(test)[:, 1], reference)
    groups = group_features(pre, values[0])
    assert {"home_ownership", "loan_purpose", "credit_utilization"} <= groups.keys()
    assert base + sum(groups.values()) == pytest.approx(reference[0], abs=1e-5)


def test_legacy_and_embedded_background(fitted):
    model, pre, _, x = fitted
    old = copy.copy(pre)
    old.__dict__.pop("shap_background_", None)
    new = copy.copy(old)
    new.shap_background_ = _background(old)
    np.testing.assert_allclose(
        compute_ensemble_shap(model, csr_matrix(x[:1]), preprocessor=old),
        compute_ensemble_shap(model, x[0], preprocessor=new))
    broken = copy.copy(new)
    broken.shap_background_ = np.zeros((30, 2))
    with pytest.raises(ValueError):
        compute_ensemble_shap(model, x, preprocessor=broken)


def test_output_shapes_and_invalid_values():
    x = np.array([[.1, -.1]])
    for output in [x, [-x, x], np.stack([-x, x], axis=-1)]:
        values, base = _positive(output, [.6, .4], x.shape)
        np.testing.assert_array_equal(values, x)
        assert base == .4
    for value in [np.nan, np.inf]:
        with pytest.raises(ValueError):
            _positive(np.array([[value, .2]]), .4, x.shape)
    with pytest.raises(ValueError):
        _positive(x, .4, (1, 3))
    verify(np.zeros_like(x), .4, [.4])
    with pytest.raises(ValueError):
        verify(x, .4, [.45])
