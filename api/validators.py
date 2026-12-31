"""
Input validation module for the RiskModel API.

Provides functions to validate and sanitize applicant data before
it is passed to the prediction pipeline.
"""

from decimal import Decimal
import logging
import math
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Canonical internal representation for debt_to_income is percentage points
# (e.g., 35% -> 35.0), matching the training dataset (data/sample_credit_data.csv).
DTI_UNIT_PERCENT = "percent"
DTI_UNIT_FRACTION = "fraction"
ALLOWED_DTI_UNITS = (DTI_UNIT_PERCENT, DTI_UNIT_FRACTION)

# Legacy API compatibility: requests omitting debt_to_income_unit are treated
# explicitly as fractional [0, 1] rather than guessing from magnitude.
DEFAULT_LEGACY_DTI_UNIT = DTI_UNIT_FRACTION

# Supported prototype input ranges (not universal financial limits).
DTI_PERCENT_MIN = 0.0
DTI_PERCENT_MAX = 100.0
DTI_FRACTION_MIN = 0.0
DTI_FRACTION_MAX = 1.0

# Required fields with their expected types and (min, max) ranges.
# None means no range constraint for that bound.
REQUIRED_FIELDS: Dict[str, Dict[str, Any]] = {
    "age": {"type": (int, float), "min": 18, "max": 120},
    "income": {"type": (int, float), "min": 0, "max": None},
    "employment_length": {"type": (int, float), "min": 0, "max": 60},
    "loan_amount": {"type": (int, float), "min": 0, "max": None},
    "interest_rate": {"type": (int, float), "min": 0, "max": 100},
    "credit_score": {"type": (int, float), "min": 300, "max": 850},
    "debt_to_income": {"type": (int, float), "min": 0, "max": None},
    "num_credit_lines": {"type": (int, float), "min": 0, "max": None},
    "num_late_payments": {"type": (int, float), "min": 0, "max": None},
    "loan_purpose": {
        "type": (str,),
        "allowed": [
            "personal", "education", "medical",
            "business", "home_improvement", "debt_consolidation",
        ],
    },
    "home_ownership": {
        "type": (str,),
        "allowed": ["own", "rent", "mortgage"],
    },
    "annual_revenue": {"type": (int, float), "min": 0, "max": None},
    "monthly_expenses": {"type": (int, float), "min": 0, "max": None},
    "savings_balance": {"type": (int, float), "min": 0, "max": None},
}


def normalize_debt_to_income(
    raw_value: Any,
    raw_unit: Any = None,
    unit_provided: bool = False,
) -> float:
    """
    Validate and normalize ``debt_to_income`` to canonical percentage points.

    Args:
        raw_value: Numeric debt_to_income value from the request.
        raw_unit: Declared unit (``'percent'`` or ``'fraction'``).
        unit_provided: Whether ``debt_to_income_unit`` was explicitly present
            in the request payload.

    Returns:
        Normalized ``debt_to_income`` as a float in percentage points [0, 100].

    Raises:
        ValueError: If the value or unit is invalid or out of range.
    """
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ValueError(
            f"Field 'debt_to_income' must be of type int or float, "
            f"got {type(raw_value).__name__}"
        )
    if not math.isfinite(raw_value):
        raise ValueError(
            f"Field 'debt_to_income' must be a finite number, got {raw_value}"
        )

    if unit_provided:
        if not isinstance(raw_unit, str):
            raise ValueError(
                f"Field 'debt_to_income_unit' must be one of {list(ALLOWED_DTI_UNITS)}, "
                f"got {type(raw_unit).__name__}"
            )
        unit = raw_unit.strip().lower()
        if unit not in ALLOWED_DTI_UNITS:
            raise ValueError(
                f"Field 'debt_to_income_unit' must be one of {list(ALLOWED_DTI_UNITS)}, "
                f"got '{unit}'"
            )
    else:
        unit = DEFAULT_LEGACY_DTI_UNIT

    if unit == DTI_UNIT_PERCENT:
        if raw_value < DTI_PERCENT_MIN or raw_value > DTI_PERCENT_MAX:
            raise ValueError(
                f"Field 'debt_to_income' with unit 'percent' must be between "
                f"{DTI_PERCENT_MIN:g} and {DTI_PERCENT_MAX:g}, got {raw_value}"
            )
        return float(raw_value)

    # unit == DTI_UNIT_FRACTION: convert to percentage points exactly once.
    if raw_value < DTI_FRACTION_MIN or raw_value > DTI_FRACTION_MAX:
        raise ValueError(
            f"Field 'debt_to_income' with unit 'fraction' must be between "
            f"{DTI_FRACTION_MIN:g} and {DTI_FRACTION_MAX:g}, got {raw_value}. "
            f"Specify debt_to_income_unit='percent' for percentage points."
        )
    return float(Decimal(str(raw_value)) * Decimal("100"))


def validate_prediction_input(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and sanitize a single prediction input dictionary.

    Checks that all required fields are present with correct types
    and that numeric values fall within acceptable ranges. String
    fields are stripped and lower-cased.

    Args:
        data: Raw input dictionary from the API request.

    Returns:
        A cleaned copy of the input dictionary with sanitized values.

    Raises:
        ValueError: If any required field is missing, has the wrong
            type, or has a value outside its permitted range.
    """
    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object")

    validated: Dict[str, Any] = {}
    errors: list = []

    for field, rules in REQUIRED_FIELDS.items():
        if field not in data:
            errors.append(f"Missing required field: '{field}'")
            continue

        value = data[field]

        if field == "debt_to_income":
            unit_provided = "debt_to_income_unit" in data
            try:
                validated["debt_to_income"] = normalize_debt_to_income(
                    raw_value=value,
                    raw_unit=data.get("debt_to_income_unit"),
                    unit_provided=unit_provided,
                )
                validated["debt_to_income_unit"] = DTI_UNIT_PERCENT
            except ValueError as exc:
                errors.append(str(exc))
            continue

        # Type check
        if isinstance(value, bool) or not isinstance(value, rules["type"]):
            expected = " or ".join(t.__name__ for t in rules["type"])
            errors.append(
                f"Field '{field}' must be of type {expected}, "
                f"got {type(value).__name__}"
            )
            continue

        # Sanitize strings
        if isinstance(value, str):
            value = value.strip().lower()
            allowed = rules.get("allowed")
            if allowed and value not in allowed:
                errors.append(
                    f"Field '{field}' must be one of {allowed}, got '{value}'"
                )
                continue

        # Range checks for numerics
        if isinstance(value, (int, float)):
            if not math.isfinite(value):
                errors.append(
                    f"Field '{field}' must be a finite number, got {value}"
                )
                continue
            min_val = rules.get("min")
            max_val = rules.get("max")
            if min_val is not None and value < min_val:
                errors.append(
                    f"Field '{field}' must be >= {min_val}, got {value}"
                )
                continue
            if max_val is not None and value > max_val:
                errors.append(
                    f"Field '{field}' must be <= {max_val}, got {value}"
                )
                continue

        validated[field] = value

    if errors:
        raise ValueError("; ".join(errors))

    logger.debug("Input validated successfully")
    return validated
