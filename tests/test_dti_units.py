"""
Regression tests for Task 10B debt_to_income unit contract and
training-serving consistency.

All tests use isolated tmp_path databases and never modify models/, reports/,
data/, or production databases.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from api.validators import (
    DTI_UNIT_FRACTION,
    DTI_UNIT_PERCENT,
    normalize_debt_to_income,
    validate_prediction_input,
)
from database import get_prediction_history
from src.data_preprocessing import _engineer_features

BASE_APPLICANT = {
    "age": 35,
    "income": 65000,
    "employment_length": 8,
    "loan_amount": 15000,
    "interest_rate": 7.5,
    "credit_score": 720,
    "num_credit_lines": 5,
    "num_late_payments": 0,
    "loan_purpose": "home_improvement",
    "home_ownership": "mortgage",
    "annual_revenue": 65000,
    "monthly_expenses": 3200,
    "savings_balance": 12000,
}


@pytest.fixture
def dti_client(app_factory):
    """Create an isolated Flask test client with an auth token."""
    app = app_factory("testing")
    from auth import create_user
    create_user(app.config["DATABASE_URI"], "dti_user", "secret123", "analyst")
    with app.test_client() as client:
        resp = client.post(
            "/api/auth/login",
            data=json.dumps({"username": "dti_user", "password": "secret123"}),
            content_type="application/json",
        )
        token = json.loads(resp.data)["token"]
        yield client, {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}, app.config["DATABASE_URI"]


class TestDTINormalization:
    """Explicit unit contract validation and normalization."""

    @pytest.mark.parametrize(
        "raw_value,unit,expected",
        [
            (35, DTI_UNIT_PERCENT, 35.0),
            (0.35, DTI_UNIT_FRACTION, 35.0),
            (75, DTI_UNIT_PERCENT, 75.0),
            (0.75, DTI_UNIT_FRACTION, 75.0),
            (0.5, DTI_UNIT_PERCENT, 0.5),
            (0.5, DTI_UNIT_FRACTION, 50.0),
            (1, DTI_UNIT_PERCENT, 1.0),
            (1, DTI_UNIT_FRACTION, 100.0),
            (0, DTI_UNIT_PERCENT, 0.0),
            (100, DTI_UNIT_PERCENT, 100.0),
            (0, DTI_UNIT_FRACTION, 0.0),
            (0.28, DTI_UNIT_FRACTION, 28.0),
            (35.75, DTI_UNIT_PERCENT, 35.75),
            (0.3575, DTI_UNIT_FRACTION, 35.75),
        ],
    )
    def test_explicit_unit_conversion(self, raw_value, unit, expected):
        payload = {
            **BASE_APPLICANT,
            "debt_to_income": raw_value,
            "debt_to_income_unit": unit,
        }
        validated = validate_prediction_input(payload)
        assert validated["debt_to_income"] == expected
        assert validated["debt_to_income_unit"] == DTI_UNIT_PERCENT

    def test_legacy_omitted_unit_defaults_explicitly_to_fraction(self):
        # No magnitude guessing: 0.5 without unit is fraction -> 50.0
        validated = validate_prediction_input({**BASE_APPLICANT, "debt_to_income": 0.5})
        assert validated["debt_to_income"] == 50.0
        assert validated["debt_to_income_unit"] == DTI_UNIT_PERCENT

        # 35 without unit violates fraction [0, 1] range and is rejected
        with pytest.raises(ValueError, match="fraction"):
            validate_prediction_input({**BASE_APPLICANT, "debt_to_income": 35})

    @pytest.mark.parametrize(
        "raw_value,raw_unit,unit_provided",
        [
            (-1, "percent", True),
            (-0.1, "fraction", True),
            (100.01, "percent", True),
            (1.01, "fraction", True),
            (35, "pct", True),
            (35, "basis_points", True),
            (35, "", True),
            (35, 123, True),
            (35, None, True),
            ("35%", "percent", True),
            ("invalid", "percent", True),
            (float("nan"), "percent", True),
            (float("inf"), "percent", True),
            (float("-inf"), "fraction", True),
            (True, "percent", True),
            (False, "fraction", True),
        ],
    )
    def test_invalid_dti_inputs_rejected(self, raw_value, raw_unit, unit_provided):
        with pytest.raises(ValueError):
            normalize_debt_to_income(raw_value, raw_unit, unit_provided=unit_provided)

    def test_credit_utilization_consistency_training_vs_inference(self):
        # Training formula in src/data_preprocessing.py:
        # credit_utilization = debt_to_income * num_credit_lines / 100.0
        raw_df = pd.DataFrame([{**BASE_APPLICANT, "debt_to_income": 35.0}])
        train_engineered = _engineer_features(raw_df)

        api_validated = validate_prediction_input({
            **BASE_APPLICANT,
            "debt_to_income": 0.35,
            "debt_to_income_unit": "fraction",
        })
        inf_engineered = _engineer_features(pd.DataFrame([api_validated]))

        assert train_engineered["debt_to_income"].iloc[0] == 35.0
        assert inf_engineered["debt_to_income"].iloc[0] == 35.0
        assert train_engineered["credit_utilization"].iloc[0] == pytest.approx(1.75)
        assert inf_engineered["credit_utilization"].iloc[0] == pytest.approx(
            train_engineered["credit_utilization"].iloc[0]
        )


class TestDTIEndToEndConsistency:
    """Critical training-serving equivalence tests across direct Python, single API, and batch API."""

    @pytest.mark.parametrize(
        "profile_overrides,dti_pct,dti_frac",
        [
            ({}, 35.0, 0.35),
            ({"age": 28, "income": 42000, "credit_score": 610, "num_credit_lines": 3, "num_late_payments": 2, "home_ownership": "rent", "loan_purpose": "debt_consolidation"}, 15.0, 0.15),
            ({"age": 52, "income": 120000, "credit_score": 780, "num_credit_lines": 8, "num_late_payments": 0, "home_ownership": "own", "loan_purpose": "business"}, 75.0, 0.75),
        ],
    )
    def test_direct_single_percent_single_fraction_and_batch_match(
        self, dti_client, profile_overrides, dti_pct, dti_frac
    ):
        client, headers, db_path = dti_client
        model = joblib.load(os.path.join(PROJECT_ROOT, "models", "ensemble_model.pkl"))
        preprocessor = joblib.load(os.path.join(PROJECT_ROOT, "models", "preprocessor.pkl"))

        applicant = {**BASE_APPLICANT, **profile_overrides}

        # A. Direct Python prediction using training units (percentage points, independent of validator)
        direct_df = _engineer_features(pd.DataFrame([{**applicant, "debt_to_income": dti_pct}]))
        direct_cu = float(direct_df["credit_utilization"].iloc[0])
        direct_vec = preprocessor.transform(direct_df)
        direct_prob = round(float(model.predict_proba(direct_vec)[0][1]), 4)
        direct_level = "low" if direct_prob < 0.3 else ("medium" if direct_prob < 0.6 else "high")

        # B. Single prediction API using percent
        pct_payload = {**applicant, "debt_to_income": dti_pct, "debt_to_income_unit": "percent"}
        r_pct = client.post("/api/predict", data=json.dumps(pct_payload), headers=headers)
        assert r_pct.status_code == 200
        pct_json = json.loads(r_pct.data)

        # C. Single prediction API using fraction
        frac_payload = {**applicant, "debt_to_income": dti_frac, "debt_to_income_unit": "fraction"}
        r_frac = client.post("/api/predict", data=json.dumps(frac_payload), headers=headers)
        assert r_frac.status_code == 200
        frac_json = json.loads(r_frac.data)

        # D. Batch prediction API with both percent and fraction
        r_batch = client.post(
            "/api/batch-predict",
            data=json.dumps([pct_payload, frac_payload]),
            headers=headers,
        )
        assert r_batch.status_code == 200
        batch_preds = json.loads(r_batch.data)["data"]["predictions"]
        assert len(batch_preds) == 2

        # Engineered features & transformed feature vectors for normalized payloads are identical
        pct_eng = _engineer_features(pd.DataFrame([validate_prediction_input(pct_payload)]))
        frac_eng = _engineer_features(pd.DataFrame([validate_prediction_input(frac_payload)]))
        assert float(pct_eng["credit_utilization"].iloc[0]) == pytest.approx(direct_cu)
        assert float(frac_eng["credit_utilization"].iloc[0]) == pytest.approx(direct_cu)

        norm_pct_vec = preprocessor.transform(pct_eng)
        norm_frac_vec = preprocessor.transform(frac_eng)
        np.testing.assert_allclose(direct_vec, norm_pct_vec, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(direct_vec, norm_frac_vec, rtol=1e-12, atol=1e-12)

        # All predictions and risk classifications match within rounding tolerance
        assert pct_json["risk_score"] == pytest.approx(direct_prob, abs=1e-4)
        assert frac_json["risk_score"] == pytest.approx(direct_prob, abs=1e-4)
        assert batch_preds[0]["risk_score"] == pytest.approx(direct_prob, abs=1e-4)
        assert batch_preds[1]["risk_score"] == pytest.approx(direct_prob, abs=1e-4)
        assert pct_json["risk_level"] == direct_level
        assert frac_json["risk_level"] == direct_level
        assert batch_preds[0]["risk_level"] == direct_level
        assert batch_preds[1]["risk_level"] == direct_level

        for prediction in (pct_json, frac_json, *batch_preds):
            assert prediction["shap_available"]
            meta = prediction["shap_metadata"]
            assert meta["output_space"] == "probability"
            assert meta["model_scope"] == "ensemble"
            assert meta["additivity_error"] <= 1e-5
            for terms in (prediction["shap_explanation"], meta["grouped_contributions"]):
                assert meta["base_value"] + sum(terms.values()) == pytest.approx(
                    prediction["risk_score"], abs=1e-5
                )
            assert prediction["shap_explanation"] == pytest.approx(pct_json["shap_explanation"])

        # Saved history records store canonical percentage points with explicit unit
        history = get_prediction_history(db_path, limit=10)
        assert len(history) == 4
        for row in history:
            assert row["shap_metadata"]["output_space"] == "probability"
            inp = json.loads(row["input_data"]) if isinstance(row["input_data"], str) else row["input_data"]
            assert inp["debt_to_income"] == dti_pct
            assert inp["debt_to_income_unit"] == "percent"

    def test_api_rejects_invalid_dti_and_unsupported_units(self, dti_client):
        client, headers, _ = dti_client

        bad_payloads = [
            {**BASE_APPLICANT, "debt_to_income": -5, "debt_to_income_unit": "percent"},
            {**BASE_APPLICANT, "debt_to_income": 150, "debt_to_income_unit": "percent"},
            {**BASE_APPLICANT, "debt_to_income": 2.0, "debt_to_income_unit": "fraction"},
            {**BASE_APPLICANT, "debt_to_income": 35, "debt_to_income_unit": "pct"},
            {**BASE_APPLICANT, "debt_to_income": "35", "debt_to_income_unit": "percent"},
            {**BASE_APPLICANT, "debt_to_income": 35},  # omitted unit defaults to fraction [0, 1]
        ]
        for payload in bad_payloads:
            resp = client.post("/api/predict", data=json.dumps(payload), headers=headers)
            assert resp.status_code == 400, f"Expected 400 for {payload}"
