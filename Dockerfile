FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    MODEL_DIR=/app/models \
    GNN_MODEL_PATH=/app/models/gnn_model.pt \
    NODES_CSV=/app/data/fraud_graph_nodes.csv \
    EDGES_CSV=/app/data/fraud_graph_edges.csv \
    XGB_MODEL_PATH=/app/models/xgb_model.pkl \
    FEATURE_COLS_JSON=/app/models/feature_columns.json \
    FEATURE_MEAN_JSON=/app/models/feature_meanings.json

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements.txt

COPY app ./app
COPY data ./data
COPY models ./models

WORKDIR /app/app

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
