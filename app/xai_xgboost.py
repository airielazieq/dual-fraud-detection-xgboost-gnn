"""
GOguard XGBoost Behavioural-Risk Inference Service
=================================================

Purpose
-------
Runtime inference logic for the GOguard / Transfer Guardian XGBoost + SHAP
behavioural anomaly module.

This service DOES:
- receive raw transfer/session input from frontend/backend
- engineer model-ready behavioural features
- predict xgb_behaviour_risk_score using the trained XGBoost regressor
- run SHAP for the current transaction
- convert top positive SHAP contributors into an LLM-ready explanation payload

This service DOES NOT:
- calculate final fused risk
- assign LOW / MEDIUM / HIGH final risk label
- call the LLM
- make the final fraud decision

The final risk score/label belongs to the downstream Risk_Engine:
Final Risk Score = 0.5(GNN Risk Score) + 0.5(XGBoost Risk Score)
"""

# =============================================================================
# 1. Imports
# =============================================================================

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb


# =============================================================================
# 2. Artifact Paths and Constants
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL_PATH = BASE_DIR / "goguard_xgb_regressor.pkl"
DEFAULT_FEATURE_COLUMNS_PATH = BASE_DIR / "feature_columns.json"
DEFAULT_FEATURE_MEANINGS_PATH = BASE_DIR / "feature_meanings.json"

EPSILON = 1e-9
DEFAULT_TOP_K_REASONS = 5


# =============================================================================
# 3. Artifact Loading
# =============================================================================

def load_json(path: Path) -> Any:
    """Load a JSON artifact from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Required JSON artifact not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_model(path: Path):
    """Load the trained XGBoost model artifact."""
    if not path.exists():
        raise FileNotFoundError(f"Trained model artifact not found: {path}")
    return joblib.load(path)


def load_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    feature_columns_path: Path = DEFAULT_FEATURE_COLUMNS_PATH,
    feature_meanings_path: Path = DEFAULT_FEATURE_MEANINGS_PATH,
):
    """
    Load all artifacts required for runtime inference.

    Returns
    -------
    model:
        Trained XGBoost regressor.
    feature_columns:
        Ordered list of feature names used during training.
    feature_meanings:
        Mapping of feature names to explanation templates.
    """
    model = load_model(model_path)
    feature_columns = load_json(feature_columns_path)
    feature_meanings = load_json(feature_meanings_path)

    if not isinstance(feature_columns, list) or not all(isinstance(c, str) for c in feature_columns):
        raise ValueError("feature_columns.json must contain a list of feature-name strings.")

    if not isinstance(feature_meanings, dict):
        raise ValueError("feature_meanings.json must contain a dictionary of feature-name templates.")

    missing_meanings = [c for c in feature_columns if c not in feature_meanings]
    if missing_meanings:
        raise ValueError(
            "feature_meanings.json is missing templates for: "
            + ", ".join(missing_meanings)
        )

    return model, feature_columns, feature_meanings


# =============================================================================
# 4. Input Validation Helpers
# =============================================================================

def _require_numeric(payload: Mapping[str, Any], key: str) -> float:
    """Read a required numeric input from the payload."""
    if key not in payload:
        raise ValueError(f"Missing required input field: {key}")
    try:
        value = float(payload[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Input field '{key}' must be numeric.") from exc
    if not np.isfinite(value):
        raise ValueError(f"Input field '{key}' must be finite.")
    return value


def _optional_numeric(payload: Mapping[str, Any], key: str, default: float) -> float:
    """Read an optional numeric input from the payload."""
    if key not in payload or payload[key] is None:
        return float(default)
    try:
        value = float(payload[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Input field '{key}' must be numeric.") from exc
    if not np.isfinite(value):
        raise ValueError(f"Input field '{key}' must be finite.")
    return value


def _to_binary(value: Any, key: str) -> int:
    """Convert a value into a strict 0/1 integer."""
    try:
        numeric = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Input field '{key}' must be binary 0/1.") from exc

    if numeric not in (0, 1):
        raise ValueError(f"Input field '{key}' must be binary 0/1.")
    return numeric


def _parse_timestamp(payload: Mapping[str, Any]) -> Tuple[int, int]:
    """
    Resolve hour_of_day and is_weekend.

    Priority:
    1. Use explicit hour_of_day and is_weekend if provided.
    2. Otherwise parse timestamp ISO string if provided.
    3. Otherwise use current UTC time.

    Returns
    -------
    (hour_of_day, is_weekend)
    """
    if "hour_of_day" in payload and "is_weekend" in payload:
        hour = int(_require_numeric(payload, "hour_of_day"))
        if not 0 <= hour <= 23:
            raise ValueError("hour_of_day must be in range 0..23.")
        is_weekend = _to_binary(payload["is_weekend"], "is_weekend")
        return hour, is_weekend

    timestamp = payload.get("timestamp")
    if timestamp:
        # Accept "2026-04-25T14:30:00+08:00" or "2026-04-25T14:30:00Z"
        if isinstance(timestamp, str) and timestamp.endswith("Z"):
            timestamp = timestamp[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(str(timestamp))
        except ValueError as exc:
            raise ValueError(
                "timestamp must be a valid ISO datetime, e.g. "
                "'2026-04-25T14:30:00+08:00'."
            ) from exc
    else:
        dt = datetime.now(timezone.utc)

    return int(dt.hour), int(dt.weekday() >= 5)


# =============================================================================
# 5. Feature Engineering
# =============================================================================

def engineer_features(raw_payload: Mapping[str, Any]) -> Dict[str, float]:
    """
    Convert raw frontend/backend transfer input into model-ready features.

    Expected raw inputs
    -------------------
    Required:
    - amount
    - wallet_balance
    - avg_txn_amount_30d
    - is_new_recipient
    - recipient_prior_txn_count
    - txn_count_last_1h
    - total_amount_last_24h
    - is_new_device_fingerprint
    - device_os_mismatch
    - failed_login_count_24h

    Timing:
    - Either provide hour_of_day and is_weekend directly,
    - OR provide timestamp,
    - OR omit both and current UTC time will be used.

    Engineered:
    - amount_to_balance_ratio = amount / wallet_balance
    - amount_spike_ratio = amount / avg_txn_amount_30d
    """
    amount = _require_numeric(raw_payload, "amount")
    wallet_balance = _require_numeric(raw_payload, "wallet_balance")
    avg_txn_amount_30d = _require_numeric(raw_payload, "avg_txn_amount_30d")

    if amount < 0:
        raise ValueError("amount must be non-negative.")
    if wallet_balance <= 0:
        raise ValueError("wallet_balance must be greater than 0.")
    if avg_txn_amount_30d <= 0:
        raise ValueError("avg_txn_amount_30d must be greater than 0.")

    hour_of_day, is_weekend = _parse_timestamp(raw_payload)

    features = {
        # Transaction amount
        "amount": amount,
        "amount_to_balance_ratio": amount / max(wallet_balance, EPSILON),

        # Recipient novelty
        "is_new_recipient": _to_binary(raw_payload.get("is_new_recipient"), "is_new_recipient"),
        "recipient_prior_txn_count": _optional_numeric(raw_payload, "recipient_prior_txn_count", 0),

        # Timing behaviour
        "hour_of_day": hour_of_day,
        "is_weekend": is_weekend,

        # Transaction velocity
        "txn_count_last_1h": _optional_numeric(raw_payload, "txn_count_last_1h", 0),
        "total_amount_last_24h": _optional_numeric(raw_payload, "total_amount_last_24h", 0),

        # Amount abnormality
        "avg_txn_amount_30d": avg_txn_amount_30d,
        "amount_spike_ratio": amount / max(avg_txn_amount_30d, EPSILON),

        # Device/session
        "is_new_device_fingerprint": _to_binary(
            raw_payload.get("is_new_device_fingerprint"),
            "is_new_device_fingerprint",
        ),
        "device_os_mismatch": _to_binary(
            raw_payload.get("device_os_mismatch"),
            "device_os_mismatch",
        ),
        "failed_login_count_24h": _optional_numeric(raw_payload, "failed_login_count_24h", 0),
    }

    # Keep count-like features non-negative.
    count_like = [
        "recipient_prior_txn_count",
        "txn_count_last_1h",
        "total_amount_last_24h",
        "failed_login_count_24h",
    ]
    for col in count_like:
        if features[col] < 0:
            raise ValueError(f"{col} must be non-negative.")

    return features


def align_features(features: Mapping[str, float], feature_columns: List[str]) -> pd.DataFrame:
    """
    Create a single-row DataFrame in the exact feature order used during training.
    """
    missing = [c for c in feature_columns if c not in features]
    if missing:
        raise ValueError("Missing engineered feature(s): " + ", ".join(missing))

    row = {col: float(features[col]) for col in feature_columns}
    return pd.DataFrame([row], columns=feature_columns)


# =============================================================================
# 6. Prediction
# =============================================================================

def predict_xgb_risk(model, X: pd.DataFrame) -> float:
    """
    Predict behavioural risk score using the trained XGBoost regressor.

    The model is expected to output a continuous risk score. The returned value
    is clipped to [0, 1] as a safety guard for downstream fusion.
    """
    prediction = float(model.predict(X)[0])
    return float(np.clip(prediction, 0.0, 1.0))


# =============================================================================
# 7. SHAP Explanation
# =============================================================================

def compute_shap_values(model, X: pd.DataFrame) -> Tuple[np.ndarray, Optional[float]]:
    """
    Compute local SHAP values for one transaction.

    Returns
    -------
    shap_values:
        1D array of SHAP values aligned to X.columns.
    base_value:
        SHAP expected/base value if available.
    """
    try:
        explainer = shap.TreeExplainer(model)
        explanation = explainer(X)
        values = np.asarray(explanation.values)
        base_values = getattr(explanation, "base_values", None)

        if values.ndim == 2:
            shap_values = values[0]
        else:
            shap_values = values

        base_value = None
        if base_values is not None:
            base_arr = np.asarray(base_values)
            base_value = float(base_arr[0]) if base_arr.ndim > 0 else float(base_arr)

        return shap_values.astype(float), base_value

    except Exception:
        # Compatibility fallback for older SHAP versions.
        try:
            values = explainer.shap_values(X)
            values = np.asarray(values)
            if values.ndim == 2:
                shap_values = values[0]
            else:
                shap_values = values

            expected_value = getattr(explainer, "expected_value", None)
            if isinstance(expected_value, (list, tuple, np.ndarray)):
                base_value = float(np.asarray(expected_value).ravel()[0])
            elif expected_value is not None:
                base_value = float(expected_value)
            else:
                base_value = None

            return shap_values.astype(float), base_value
        except Exception:
            return compute_native_xgb_contribs(model, X)


def compute_native_xgb_contribs(model, X: pd.DataFrame) -> Tuple[np.ndarray, Optional[float]]:
    """
    Compute SHAP-style feature contributions using XGBoost's native predictor.

    This handles newer XGBoost model metadata that some SHAP versions cannot
    parse, while still returning local per-feature contributions plus bias.
    """
    booster = model.get_booster() if hasattr(model, "get_booster") else model
    dmatrix = xgb.DMatrix(X, feature_names=list(X.columns))
    contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True))

    if contribs.ndim != 2 or contribs.shape[0] != 1:
        raise ValueError("Unexpected XGBoost contribution output shape.")

    row = contribs[0].astype(float)
    if len(row) == len(X.columns) + 1:
        return row[:-1], float(row[-1])
    if len(row) == len(X.columns):
        return row, None

    raise ValueError("XGBoost contribution length does not match feature columns.")


# =============================================================================
# 8. Feature Meaning Rendering
# =============================================================================

def _format_meaning(template: str, value: float) -> str:
    """
    Render a feature-meaning template using common formatting variables.

    Supported placeholders:
    - {value}
    - {value_rounded}
    - {percent_value}
    - {rm_value}
    - {hour_value}
    - {int_value}
    """
    format_values = {
        "value": value,
        "value_rounded": round(float(value), 2),
        "percent_value": round(float(value) * 100, 0),
        "rm_value": f"{float(value):,.2f}",
        "hour_value": f"{int(round(float(value))) % 24:02d}:00",
        "int_value": int(round(float(value))),
    }

    try:
        return template.format(**format_values)
    except KeyError as exc:
        raise ValueError(
            f"Unsupported placeholder {exc} in feature meaning template: {template}"
        ) from exc


def build_shap_reason_payload(
    X: pd.DataFrame,
    shap_values: np.ndarray,
    feature_meanings: Mapping[str, str],
    top_k: int = DEFAULT_TOP_K_REASONS,
) -> List[Dict[str, Any]]:
    """
    Extract top positive SHAP contributors and attach plain-language meanings.

    Only positive SHAP values are included because this payload is intended to
    explain why the XGBoost risk score increased.
    """
    if len(shap_values) != len(X.columns):
        raise ValueError("SHAP values length does not match number of feature columns.")

    row = X.iloc[0]
    reasons: List[Dict[str, Any]] = []

    for feature, shap_value in zip(X.columns, shap_values):
        shap_value = float(shap_value)

        # For warning generation, keep only risk-increasing contributors.
        if shap_value <= 0:
            continue

        actual_value = float(row[feature])
        template = feature_meanings.get(feature)

        if template is None:
            # This should already be caught by load_artifacts(), but keep this safe.
            meaning = f"{feature} contributed to the behavioural risk score."
        else:
            meaning = _format_meaning(template, actual_value)

        reasons.append(
            {
                "feature": feature,
                "actual_value": round(actual_value, 6),
                "shap_value": round(shap_value, 6),
                "meaning": meaning,
            }
        )

    reasons.sort(key=lambda item: item["shap_value"], reverse=True)
    return reasons[:top_k]


# =============================================================================
# 9. Main Inference Function
# =============================================================================

def predict_behavioural_risk(
    raw_payload: Mapping[str, Any],
    model=None,
    feature_columns: Optional[List[str]] = None,
    feature_meanings: Optional[Mapping[str, str]] = None,
    top_k_reasons: int = DEFAULT_TOP_K_REASONS,
) -> Dict[str, Any]:
    """
    Run the complete XGBoost + SHAP behavioural-risk inference pipeline.

    Parameters
    ----------
    raw_payload:
        Raw transfer/session input from frontend/backend.
    model, feature_columns, feature_meanings:
        Optional preloaded artifacts. If not supplied, artifacts are loaded from
        default paths beside this file.
    top_k_reasons:
        Number of top positive SHAP contributors to return.

    Returns
    -------
    Dictionary ready to be returned to the backend/Risk_Engine.
    """
    if model is None or feature_columns is None or feature_meanings is None:
        model, feature_columns, feature_meanings = load_artifacts()

    engineered_features = engineer_features(raw_payload)
    X = align_features(engineered_features, feature_columns)

    xgb_risk_score = predict_xgb_risk(model, X)
    shap_values, base_value = compute_shap_values(model, X)

    top_risk_reasons = build_shap_reason_payload(
        X=X,
        shap_values=shap_values,
        feature_meanings=feature_meanings,
        top_k=top_k_reasons,
    )

    response = {
        "xgb_behaviour_risk_score": round(xgb_risk_score, 6),
        "xgboost_explanation_payload": {
            "base_value": round(base_value, 6) if base_value is not None else None,
            "top_risk_reasons": top_risk_reasons,
        },
        "model_input_features": {
            col: round(float(X.iloc[0][col]), 6) for col in feature_columns
        },
    }

    return response


# =============================================================================
# 10. Optional CLI for Local Testing
# =============================================================================

EXAMPLE_INPUT = {
    "amount": 5000,
    "wallet_balance": 6000,
    "avg_txn_amount_30d": 250,
    "is_new_recipient": 1,
    "recipient_prior_txn_count": 0,
    "timestamp": "2026-04-25T23:15:00+08:00",
    "txn_count_last_1h": 3,
    "total_amount_last_24h": 6200,
    "is_new_device_fingerprint": 1,
    "device_os_mismatch": 1,
    "failed_login_count_24h": 2,
}


def main() -> None:
    """
    Local test runner.

    Usage
    -----
    python inference.py --input-json '{"amount":5000, ...}'
    python inference.py --input-file sample_input.json
    python inference.py --example
    """
    parser = argparse.ArgumentParser(description="GOguard XGBoost behavioural-risk inference")
    parser.add_argument("--input-json", type=str, default=None, help="Raw input payload as JSON string")
    parser.add_argument("--input-file", type=str, default=None, help="Path to raw input JSON file")
    parser.add_argument("--example", action="store_true", help="Run with built-in example input")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K_REASONS, help="Top SHAP reasons to return")

    args = parser.parse_args()

    if args.example:
        payload = EXAMPLE_INPUT
    elif args.input_json:
        payload = json.loads(args.input_json)
    elif args.input_file:
        with open(args.input_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        raise SystemExit("Provide --example, --input-json, or --input-file.")

    result = predict_behavioural_risk(payload, top_k_reasons=args.top_k)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
