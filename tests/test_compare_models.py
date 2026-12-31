"""Regression checks for the read-only comparison command."""
import json

import numpy as np
import pytest

from scripts.compare_models import compare, paired_auc_gap, summarize


def test_correct_confusion_counts_and_zero_baseline():
    y = np.array([0, 0, 1, 1, 1])
    score = np.array([0.1, 0.7, 0.2, 0.6, 0.85])
    row = summarize(y, score, score >= .6)
    assert [row[k] for k in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 2]
    assert row["recall"] == pytest.approx(2 / 3)
    baseline = summarize(y, np.zeros(5), np.zeros(5))
    assert baseline["accuracy"] == .4
    assert baseline["recall"] == baseline["precision"] == baseline["f1"] == 0
    assert baseline["roc_auc"] == .5


def test_paired_bootstrap_respects_ties_and_orientation():
    y = np.array([0, 0, 1, 1])
    tied = np.ones(4)
    assert paired_auc_gap(y, tied, tied, 30)["interval_95"] == [0, 0]
    assert paired_auc_gap(y, y, tied, 30)["interval_95"] == [.5, .5]
    assert paired_auc_gap(y, 1 - y, y, 30)["gap"] == -1
    with pytest.raises(ValueError):
        paired_auc_gap(tied, y, y)


def test_compare_saved_models_on_same_rows():
    report = compare()
    json.dumps(report, allow_nan=False)
    assert set(report["models"]) == {"XGBoost", "LightGBM", "Ensemble"}
    for name, stats in report["models"].items():
        lower, higher = (report["flags_at_or_above"][name][k] for k in ("0.3", "0.6"))
        for row in (lower, higher, stats):
            assert row["tp"] + row["fn"] == report["defaults"]
            assert row["tn"] + row["fp"] == report["test_rows"] - report["defaults"]
        assert lower["tp"] >= higher["tp"]
        assert lower["fp"] >= higher["fp"]
