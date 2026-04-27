# Risk Detection API

FastAPI service for transaction risk detection using two explainable AI paths:

- A graph neural network (GNN) that evaluates phone-number risk from contact-network structure.
- An XGBoost behavioural model that evaluates transfer/session risk and produces SHAP-style reasons.
- A local GGUF language model that turns the model explanations into a short, plain-language warning for non-technical users.

The API accepts a `phone_number` and transaction `amount`, runs both model pipelines, and returns a user-facing safety summary plus raw model risk scores.

## Repository Structure

```text
.
├── app/
│   ├── main.py              # FastAPI entry point and route definitions
│   ├── load.py              # Model loading, inference orchestration, LLM summary
│   ├── xai_gnn.py           # GNN model, graph loading, and GNNExplainer helpers
│   ├── xai_xgboost.py       # XGBoost feature engineering, prediction, and SHAP helpers
│   └── requirements.txt     # Python runtime dependencies
├── data/
│   ├── fraud_graph_edges.csv
│   └── fraud_graph_nodes.csv
├── models/
│   ├── feature_columns.json
│   ├── feature_meanings.json
│   ├── gnn_model.pt
│   └── xgb_model.pkl
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Runtime Flow

1. The FastAPI lifespan hook calls `load.initialise()` when the service starts.
2. `load.py` loads graph data, the trained GNN checkpoint, the XGBoost model, feature metadata, and the local GGUF LLM.
3. `POST /predict` validates `phone_number` and `amount`.
4. The GNN branch resolves the phone number in the graph, predicts graph risk, and extracts GNNExplainer feature and edge reasons.
5. The XGBoost branch builds behavioural features, predicts transaction risk, and extracts SHAP-style top contributors.
6. The LLM converts the internal XAI output into a short warning for an elderly or non-technical user.

## Requirements

- Python 3.10 or newer is recommended.
- Enough disk space for Python ML dependencies and the downloaded GGUF model.
- Internet access on first startup to download `unsloth/Qwen3.5-2B-GGUF` from Hugging Face, unless it is already cached.
- Optional GPU support for PyTorch and llama-cpp acceleration.

## Local Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Run the API from the repository root:

```bash
cd app
uvicorn main:app --host 0.0.0.0 --port 8000
```

The service will load the ML artifacts during startup. Startup can take time because the LLM is downloaded and initialized.

## Environment Variables

Defaults are configured for this repository layout. Override them only when artifacts live elsewhere.

| Variable | Default | Description |
| --- | --- | --- |
| `DATA_DIR` | `/root/data` | Directory containing graph CSV files. |
| `MODEL_DIR` | `/root/models` | Directory containing model artifacts and JSON metadata. |
| `GNN_MODEL_PATH` | `$MODEL_DIR/gnn_model.pt` | Trained GNN checkpoint. |
| `NODES_CSV` | `$DATA_DIR/fraud_graph_nodes.csv` | Graph node data. |
| `EDGES_CSV` | `$DATA_DIR/fraud_graph_edges.csv` | Graph edge data. |
| `GNN_EXPLAINER_EPOCHS` | `200` | Number of GNNExplainer optimization epochs per prediction. Lower this for faster responses. |
| `XGB_MODEL_PATH` | `$MODEL_DIR/xgb_model.pkl` | Trained XGBoost model artifact. |
| `FEATURE_COLS_JSON` | `$MODEL_DIR/feature_columns.json` | Ordered XGBoost feature list. |
| `FEATURE_MEAN_JSON` | `$MODEL_DIR/feature_meanings.json` | Human-readable feature meaning templates. |

For local development outside `/root`, use `.env.example` as a reference and set paths to your checkout location.

## API Reference

### `GET /health`

Returns service readiness.

Successful response:

```json
{
  "status": "ok"
}
```

If models are still loading or failed to load, the endpoint returns `503`.

### `POST /predict`

Request body:

```json
{
  "phone_number": "60123456789",
  "amount": 1200.0
}
```

Response body:

```json
{
  "summary": "This transaction may be unsafe.\n\nReasons:\n- ...",
  "gnn_risk_score": 0.7134,
  "xgboost_risk_score": 0.6221
}
```

Status codes:

- `200`: Prediction completed.
- `404`: Phone number was not found in the graph dataset.
- `422`: Request validation failed.
- `500`: Inference or unexpected server error.

## Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"phone_number":"60123456789","amount":1200}'
```

## Docker

Build the image:

```bash
docker build -t risk-detection-api .
```

Run the container:

```bash
docker run --rm -p 8000:8000 risk-detection-api
```

The Docker image includes the repository data and model artifacts. The GGUF model is still downloaded by `huggingface-hub` during first startup unless the Hugging Face cache is mounted.

## Notes for Production

- Restrict CORS in `app/main.py`; it currently allows all origins for development.
- Replace placeholder/default behavioural values in `load.DEFAULT_XGB_BEHAVIOUR_PAYLOAD` when upstream session data is available.
- Consider lowering `GNN_EXPLAINER_EPOCHS` or running explanations asynchronously if latency is too high.
- Keep model artifacts versioned deliberately. The current artifacts are small enough for normal GitHub storage, but larger future checkpoints may require Git LFS or external object storage.
- Do not expose raw XAI payloads directly to end users without reviewing privacy and fraud-risk disclosure requirements.

## Validation

Before publishing, run:

```bash
python3 -m py_compile app/main.py app/load.py app/xai_gnn.py app/xai_xgboost.py
```

For a full runtime check:

```bash
cd app
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then call `/health` and `/predict` with a phone number that exists in `data/fraud_graph_nodes.csv`.
