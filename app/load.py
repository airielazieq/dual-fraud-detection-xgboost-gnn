"""
load.py — Model loading, inference, XAI, and LLM summarisation.

Responsibilities
----------------
1. Load GNN model (.pt), XGBoost model (.pkl), graph data (nodes.csv / edges.csv),
   XGBoost feature metadata (JSON), and the Qwen3-2B GGUF LLM — once, at startup.
2. run_pipeline(phone_number, amount) → dict
       • GNN inference + XAI  → xai_gnn  (dict)
       • XGBoost inference + XAI → xai_xgb (dict)
       • LLM summarises both   → plain-text summary

Exceptions
----------
PhoneNotFoundError  — phone_number not present in the graph / dataset
InferenceError      — anything that goes wrong during model inference
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F

# LLM — llama-cpp-python loads GGUF models locally (CPU/GPU)
from llama_cpp import Llama

import xai_gnn
import xai_xgboost

logger = logging.getLogger("load")

# ---------------------------------------------------------------------------
# ── Paths ──────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------
DATA_DIR          = Path(os.getenv("DATA_DIR", "/root/data"))
MODEL_DIR         = Path(os.getenv("MODEL_DIR", "/root/models"))

GNN_MODEL_PATH    = Path(os.getenv("GNN_MODEL_PATH", str(MODEL_DIR / "gnn_model.pt")))
NODES_CSV         = Path(os.getenv("NODES_CSV", str(DATA_DIR / "fraud_graph_nodes.csv")))
EDGES_CSV         = Path(os.getenv("EDGES_CSV", str(DATA_DIR / "fraud_graph_edges.csv")))
GNN_EXPLAINER_EPOCHS = int(os.getenv("GNN_EXPLAINER_EPOCHS", "200"))

XGB_MODEL_PATH    = Path(os.getenv("XGB_MODEL_PATH", str(MODEL_DIR / "xgb_model.pkl")))
FEATURE_COLS_JSON = Path(os.getenv("FEATURE_COLS_JSON", str(MODEL_DIR / "feature_columns.json")))
FEATURE_MEAN_JSON = Path(os.getenv("FEATURE_MEAN_JSON", str(MODEL_DIR / "feature_meanings.json")))

DEFAULT_XGB_BEHAVIOUR_PAYLOAD: dict[str, Any] = {
    "wallet_balance": 6000.0,
    "avg_txn_amount_30d": 250.0,
    "is_new_recipient": 1,
    "recipient_prior_txn_count": 0,
    "txn_count_last_1h": 3,
    "total_amount_last_24h": 6200.0,
    "is_new_device_fingerprint": 1,
    "device_os_mismatch": 1,
    "failed_login_count_24h": 2,
}

# GGUF model — downloaded once to local cache via huggingface-hub
LLM_REPO_ID       = "unsloth/Qwen3.5-2B-GGUF"
LLM_FILENAME      = "Qwen3.5-2B-Q4_K_M.gguf"   # 4-bit quant, good CPU perf
LLM_N_CTX         = 2048
LLM_MAX_TOKENS    = 512

# ---------------------------------------------------------------------------
# ── Custom exceptions ───────────────────────────────────────────────────────
# ---------------------------------------------------------------------------
class PhoneNotFoundError(Exception):
    """Raised when phone_number cannot be found in the graph/dataset."""

class InferenceError(Exception):
    """Raised when any model inference step fails."""


# ---------------------------------------------------------------------------
# ── Module-level state (populated by initialise()) ─────────────────────────
# ---------------------------------------------------------------------------
_state: dict[str, Any] = {
    "ready":           False,
    "gnn_model":       None,
    "gnn_data":        None,
    "xgb_model":       None,
    "feature_cols":    None,
    "feature_means":   None,
    "llm":             None,
}


# ===========================================================================
# 1. INITIALISATION
# ===========================================================================

def initialise() -> None:
    """Load all models into module-level _state. Called once at startup."""
    _load_gnn_artifacts()
    _load_xgboost_artifacts()
    _load_llm()
    _state["ready"] = True
    logger.info("All models initialised successfully.")


def models_ready() -> bool:
    return bool(_state["ready"])


# ---------------------------------------------------------------------------
# GNN artifacts
# ---------------------------------------------------------------------------
def _load_gnn_artifacts() -> None:
    logger.info("Loading GNN graph data from %s and %s …", NODES_CSV, EDGES_CSV)
    try:
        data = xai_gnn.load_data(str(NODES_CSV), str(EDGES_CSV))
        model = xai_gnn.load_model(
            checkpoint=str(GNN_MODEL_PATH),
            in_dim=data.x.size(1),
            edge_dim=data.edge_attr.size(1),
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load GNN artifacts: {exc}") from exc

    _state["gnn_data"] = data
    _state["gnn_model"] = model
    logger.info(
        "GNN artifacts loaded: %d nodes, %d edges, %d node features.",
        data.num_nodes,
        data.edge_index.shape[1],
        data.x.size(1),
    )


# ---------------------------------------------------------------------------
# XGBoost model
# ---------------------------------------------------------------------------
def _load_xgboost_artifacts() -> None:
    logger.info("Loading XGBoost artifacts from %s …", XGB_MODEL_PATH)
    try:
        xgb_model, feature_cols, feature_means = xai_xgboost.load_artifacts(
            model_path=XGB_MODEL_PATH,
            feature_columns_path=FEATURE_COLS_JSON,
            feature_meanings_path=FEATURE_MEAN_JSON,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load XGBoost artifacts: {exc}") from exc

    _state["xgb_model"]    = xgb_model
    _state["feature_cols"] = feature_cols
    _state["feature_means"] = feature_means
    logger.info("XGBoost model loaded (%d features).", len(feature_cols))


# ---------------------------------------------------------------------------
# LLM (GGUF via llama-cpp-python)
# ---------------------------------------------------------------------------
def _load_llm() -> None:
    logger.info("Downloading / loading LLM %s :: %s …", LLM_REPO_ID, LLM_FILENAME)
    from huggingface_hub import hf_hub_download

    gguf_path = hf_hub_download(repo_id=LLM_REPO_ID, filename=LLM_FILENAME)
    llm = Llama(
        model_path=gguf_path,
        n_ctx=LLM_N_CTX,
        n_gpu_layers=-1,       # use all available GPU layers; 0 for CPU-only
        verbose=False,
    )
    _state["llm"] = llm
    logger.info("LLM loaded from %s.", gguf_path)


# ===========================================================================
# 2. PIPELINE
# ===========================================================================

def run_pipeline(phone_number: str, amount: float) -> dict:
    """
    Orchestrate GNN + XGBoost inference + XAI + LLM summarisation.

    Returns
    -------
    {
        "summary":            str,    # LLM text
        "gnn_risk_score":     float,
        "xgboost_risk_score": float,
    }
    """
    phone_number = str(phone_number).strip()

    # ── GNN branch ─────────────────────────────────────────────────────────
    gnn_score, xai_gnn = _gnn_inference_and_xai(phone_number)

    # ── XGBoost branch ─────────────────────────────────────────────────────
    xgb_score, xai_xgb = _xgb_inference_and_xai(phone_number, amount)

    # ── LLM summarisation ──────────────────────────────────────────────────
    summary = _llm_summarise(xai_gnn, xai_xgb, gnn_score, xgb_score)

    return {
        "summary":            summary,
        "gnn_risk_score":     round(float(gnn_score), 4),
        "xgboost_risk_score": round(float(xgb_score), 4),
    }


# ===========================================================================
# 3. GNN INFERENCE + XAI
# ===========================================================================

def _gnn_inference_and_xai(phone_number: str) -> tuple[float, dict]:
    """Run the GNN + GNNExplainer flow implemented in xai_gnn.py."""
    data = _state["gnn_data"]
    model: torch.nn.Module = _state["gnn_model"]

    try:
        phone_key = _normalise_lookup_key(phone_number, data.phone_to_node_id)
        if phone_key not in data.phone_to_node_id:
            phone_key = _normalise_lookup_key(phone_number, data.node_id_to_idx)
        node_idx, node_id = xai_gnn.resolve_phone(phone_key, data)
    except ValueError as exc:
        raise PhoneNotFoundError(str(exc)) from exc

    try:
        with torch.no_grad():
            logits = model(
                data.x.to(xai_gnn.DEVICE),
                data.edge_index.to(xai_gnn.DEVICE),
                data.edge_attr.to(xai_gnn.DEVICE),
            )
            probs = F.softmax(logits, dim=1)
            risk_score = float(probs[node_idx, 1].item())
            prediction = int(probs[node_idx].argmax().item())
            true_label = int(data.y[node_idx].item())
    except Exception as exc:
        raise InferenceError(f"GNN forward pass failed: {exc}") from exc

    try:
        node_feat_mask, edge_mask = xai_gnn.run_gnn_explainer(
            model,
            data,
            node_idx,
            epochs=GNN_EXPLAINER_EPOCHS,
        )
        top_features = xai_gnn.rank_features(node_feat_mask, node_idx, data, top_k=5)
        top_edges = xai_gnn.rank_edges(edge_mask, node_idx, data, top_k=5)
        neighbourhood = xai_gnn.neighbourhood_profile(node_idx, data, num_hops=2)
    except Exception as exc:
        raise InferenceError(f"GNN explanation failed: {exc}") from exc

    xai_output = {
        "model": "GNN",
        "phone": phone_number,
        "node_id": node_id,
        "node_idx": node_idx,
        "true_label": true_label,
        "prediction": prediction,
        "risk_score": round(risk_score, 4),
        "top_features": top_features,
        "top_edges": [{k: v for k, v in edge.items() if k != "edge_index"} for edge in top_edges],
        "neighbourhood": neighbourhood,
        "explanation": _gnn_text_explanation(risk_score, top_features, neighbourhood),
    }

    return risk_score, xai_output


# ===========================================================================
# 4. XGBOOST INFERENCE + XAI
# ===========================================================================

def _xgb_inference_and_xai(phone_number: str, amount: float) -> tuple[float, dict]:
    """Run the XGBoost + SHAP flow implemented in xai_xgboost.py."""
    payload = _build_xgb_payload(phone_number, amount)

    try:
        engineered_features = xai_xgboost.engineer_features(payload)
        X = xai_xgboost.align_features(engineered_features, _state["feature_cols"])
        risk_score = xai_xgboost.predict_xgb_risk(_state["xgb_model"], X)
    except Exception as exc:
        raise InferenceError(f"XGBoost inference failed: {exc}") from exc

    try:
        shap_values, base_value = xai_xgboost.compute_shap_values(_state["xgb_model"], X)
        top_reasons = xai_xgboost.build_shap_reason_payload(
            X=X,
            shap_values=shap_values,
            feature_meanings=_state["feature_means"],
        )
    except Exception as exc:
        logger.warning("XGBoost SHAP explanation failed; continuing without SHAP: %s", exc)
        base_value = None
        top_reasons = []

    xgb_result = {
        "xgb_behaviour_risk_score": round(float(risk_score), 6),
        "xgboost_explanation_payload": {
            "base_value": round(float(base_value), 6) if base_value is not None else None,
            "top_risk_reasons": top_reasons,
        },
        "model_input_features": {
            col: round(float(X.iloc[0][col]), 6) for col in _state["feature_cols"]
        },
    }
    xai_output = _format_xgb_xai_output(phone_number, amount, xgb_result)
    return risk_score, xai_output


def _gnn_text_explanation(
    score: float,
    top_features: list[dict],
    neighbourhood: dict,
) -> str:
    scam_ratio = neighbourhood.get("direct_scam_ratio", 0)
    scam_count = neighbourhood.get("direct_scam_count", 0)
    total = neighbourhood.get("direct_total", 0)
    if scam_count:
        network_reason = (
            f"it is connected to {scam_count} suspicious contact(s) "
            f"out of {total} nearby contact(s)"
        )
    elif scam_ratio > 0:
        network_reason = "it has signs of being close to a suspicious contact network"
    else:
        network_reason = "its contact network still shows unusual risk signals"
    return network_reason


# ===========================================================================
# 5. LLM SUMMARISATION
# ===========================================================================

_SYSTEM_PROMPT = """\
You are a transaction safety assistant. \
Write for an elderly or non-technical user in very simple language. \
Use "your account" and "you"; do not say "the user's account". \
Do not mention GNN, XGBoost, SHAP, models, scores, percentages, or technical labels. \
Use this exact format:
Opening sentence: "This transaction is likely unsafe." or "This transaction may be unsafe."
Then a "Reasons:" line with 2 to 5 short bullet points.
End with one recommendation sentence, such as "It is recommended to not send the money unless this recipient has been verified."
Keep every bullet short and easy to understand. \
Respond with only the user-facing message.\
"""


def _llm_summarise(
    xai_gnn: dict,
    xai_xgb: dict,
    gnn_score: float,
    xgb_score: float,
) -> str:
    llm: Llama = _state["llm"]

    reasons = _build_user_friendly_reasons(xai_gnn, xai_xgb)
    combined_json = json.dumps(
        {
            "gnn_analysis":     xai_gnn,
            "xgboost_analysis": xai_xgb,
        },
        indent=2,
        default=_json_default,
    )

    user_message = (
        f"Internal risk values: graph={gnn_score:.4f}, behaviour={xgb_score:.4f}\n\n"
        "Use these plain-language reasons when writing the bullet points:\n"
        + "\n".join(f"- {reason}" for reason in reasons)
        + "\n\n"
        f"Detailed XAI output:\n{combined_json}\n\n"
        "Write the user-facing transaction warning in the required format."
    )

    try:
        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.3,      # low temp for consistent, factual output
            top_p=0.9,
        )
        summary: str = response["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        logger.error("LLM summarisation failed: %s", exc, exc_info=True)
        # Graceful degradation — return structured fallback text
        summary = _fallback_summary(gnn_score, xgb_score, xai_gnn, xai_xgb)

    return summary


def _fallback_summary(
    gnn_score: float,
    xgb_score: float,
    xai_gnn: dict,
    xai_xgb: dict,
) -> str:
    avg = (gnn_score + xgb_score) / 2
    reasons = _build_user_friendly_reasons(xai_gnn, xai_xgb)

    if avg > 0.7:
        opener = "This transaction is likely unsafe."
        action = "It is recommended to not send the money unless this recipient has been verified."
    elif avg > 0.4:
        opener = "This transaction may be unsafe."
        action = "It is recommended to review this recipient carefully before sending the money."
    else:
        opener = "This transaction looks safer, but please stay alert."
        action = "It is recommended to continue only if you trust and recognize this recipient."

    bullets = "\n".join(f"- {reason}" for reason in reasons)
    return f"{opener}\n\nReasons:\n{bullets}\n\n{action}"


# ===========================================================================
# Helpers
# ===========================================================================

def _normalise_lookup_key(value: str, lookup: dict) -> Any:
    """Return the lookup key with the same type used by loaded artifacts."""
    if value in lookup:
        return value

    for key in lookup:
        if str(key) == str(value):
            return key

    try:
        numeric = int(value)
    except (TypeError, ValueError):
        return value

    if numeric in lookup:
        return numeric
    return value


def _json_default(value: Any) -> Any:
    """Convert numpy/torch scalar values emitted by XAI helpers for JSON."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _build_xgb_payload(phone_number: str, amount: float) -> dict[str, Any]:
    """
    Build the raw behavioural payload expected by xai_xgboost.py.

    The public API intentionally receives only phone_number and amount. The
    XGBoost behavioural model still requires session fields, so those are fixed
    here until the upstream backend can provide real values.
    """
    data = _state["gnn_data"]
    node_df: pd.DataFrame = data.nodes_df
    phone_col = _find_column(node_df, ["phone_number", "phone", "node_id"])
    row = node_df[node_df[phone_col].astype(str) == str(phone_number)]

    if row.empty:
        raise PhoneNotFoundError(
            f"Phone number '{phone_number}' not found in nodes dataset."
        )

    payload = {
        **row.iloc[0].to_dict(),
        **DEFAULT_XGB_BEHAVIOUR_PAYLOAD,
    }
    payload["amount"] = float(amount)
    return payload


def _format_xgb_xai_output(
    phone_number: str,
    amount: float,
    xgb_result: dict[str, Any],
) -> dict[str, Any]:
    risk_score = float(xgb_result["xgb_behaviour_risk_score"])
    top_reasons = xgb_result.get("xgboost_explanation_payload", {}).get(
        "top_risk_reasons",
        [],
    )

    return {
        "model": "XGBoost",
        "phone": phone_number,
        "risk_score": round(risk_score, 4),
        "amount": amount,
        "top_risk_reasons": top_reasons,
        "model_input_features": xgb_result.get("model_input_features", {}),
        "base_value": xgb_result.get("xgboost_explanation_payload", {}).get("base_value"),
        "explanation": _xgb_text_explanation(risk_score, top_reasons, amount),
    }


def _xgb_text_explanation(
    score: float,
    top_reasons: list[dict],
    amount: float,
) -> str:
    reasons = "; ".join(
        _clean_reason_text(reason.get("meaning") or reason.get("feature", ""))
        for reason in top_reasons[:3]
    )
    if not reasons:
        reasons = "the transfer behaviour looks unusual"
    return (
        f"The transfer may be unsafe because {reasons}."
    )


def _build_user_friendly_reasons(xai_gnn: dict, xai_xgb: dict) -> list[str]:
    reasons: list[str] = []

    graph_reason = _clean_reason_text(xai_gnn.get("explanation", ""))
    if graph_reason:
        reasons.append(_to_user_language(graph_reason))

    for reason in xai_xgb.get("top_risk_reasons", [])[:4]:
        meaning = _clean_reason_text(reason.get("meaning") or reason.get("feature", ""))
        if meaning:
            reasons.append(_to_user_language(meaning))

    defaults = [
        "The transfer amount looks unusual for your account",
        "This recipient has not built enough trusted history with your account",
        "The transfer pattern looks different from normal activity",
    ]
    for default in defaults:
        if len(reasons) >= 3:
            break
        reasons.append(default)

    deduped: list[str] = []
    seen: set[str] = set()
    for reason in reasons:
        normalized = reason.lower()
        if normalized not in seen:
            seen.add(normalized)
            deduped.append(reason)

    return deduped[:5]


def _to_user_language(text: str) -> str:
    replacements = {
        "the user's": "your",
        "The user's": "Your",
        "user's": "your",
        "User's": "Your",
        "the user has": "you have",
        "The user has": "You have",
        "the user made": "you made",
        "The user made": "You made",
        "the phone number": "this recipient",
        "The phone number": "This recipient",
        "contact(s)": "contacts",
        "time(s)": "times",
        "transfer(s)": "transfers",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text[:1].upper() + text[1:]


def _clean_reason_text(text: str) -> str:
    return str(text).strip().rstrip(".")


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    """Return the first matching column name (case-insensitive), or raise."""
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    raise KeyError(
        f"Could not find any of {candidates} in columns: {list(df.columns)}"
    )
