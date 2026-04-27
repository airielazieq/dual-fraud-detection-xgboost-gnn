"""
main.py — FastAPI entry point for fraud/risk detection API.
Handles routing, request validation, and orchestration.
Receives: phone_number + amount from AWS Amplify
Returns:  LLM-generated plain-text summary from GNN + XGBoost XAI outputs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

import load  # load.py — all ML/inference logic lives here

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Lifespan — load heavy models once at startup, not per request
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Server starting — loading models ===")
    load.initialise()          # blocks until all models are ready
    logger.info("=== All models loaded — ready to serve ===")
    yield
    logger.info("=== Server shutting down ===")


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Risk Detection API",
    description=(
        "GNN + XGBoost inference with Explainable-AI, "
        "summarised by a local LLM (Qwen3-2B-GGUF)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this for production
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    phone_number: str
    amount: float

    @field_validator("phone_number")
    @classmethod
    def phone_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("phone_number must not be empty")
        return v

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("amount must be greater than 0")
        return v


class PredictResponse(BaseModel):
    summary: str                    # LLM plain-text output
    gnn_risk_score: float           # raw GNN score [0, 1]
    xgboost_risk_score: float       # raw XGBoost score [0, 1]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    """Liveness probe — returns 200 if models are ready."""
    if not load.models_ready():
        raise HTTPException(status_code=503, detail="Models not yet loaded")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(body: PredictRequest):
    """
    Main inference endpoint.

    Flow:
        1. GNN inference  → XAI → xai_gnn.json
        2. XGBoost inference → XAI → xai_xgb.json
        3. LLM reads both JSONs → plain-text summary
        4. Return summary + raw scores to caller
    """
    logger.info("Received request: phone=%s amount=%.2f", body.phone_number, body.amount)

    try:
        result = load.run_pipeline(
            phone_number=body.phone_number,
            amount=body.amount,
        )
    except load.PhoneNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except load.InferenceError as exc:
        logger.error("Inference error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Inference failed — see server logs") from exc
    except Exception as exc:                        # noqa: BLE001
        logger.error("Unexpected error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Unexpected server error") from exc

    logger.info(
        "Pipeline complete: gnn=%.4f xgb=%.4f",
        result["gnn_risk_score"],
        result["xgboost_risk_score"],
    )
    return PredictResponse(**result)


# ---------------------------------------------------------------------------
# Global error handler (keeps JSON shape consistent)
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)