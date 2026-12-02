"""REST API for the course churn model."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
MODEL = None
REGISTRY = CollectorRegistry()
PREDICTIONS = Counter(
    "prediction_requests_total", "Number of prediction records processed", registry=REGISTRY
)
LATENCY = Histogram(
    "prediction_request_seconds", "Prediction request latency", registry=REGISTRY
)


class PredictionRequest(BaseModel):
    customer_id: int = Field(gt=0)
    age: float = Field(ge=18, le=90)
    income: float = Field(gt=0)
    tenure_months: int = Field(ge=0, le=600)
    num_products: int = Field(ge=1, le=10)
    has_credit_card: int = Field(ge=0, le=1)
    is_active: int = Field(ge=0, le=1)
    balance: float = Field(ge=0)
    num_transactions_30d: int = Field(ge=0)


class BatchPredictionRequest(BaseModel):
    records: Annotated[list[PredictionRequest], Field(min_length=1, max_length=100)]


def _features(records: list[PredictionRequest]) -> pd.DataFrame:
    rows = []
    for record in records:
        row = record.model_dump()
        row["income_per_age"] = row["income"] / row["age"]
        row["balance_per_product"] = row["balance"] / row["num_products"]
        row["is_long_tenure"] = int(row["tenure_months"] > 24)
        rows.append(row)
    default_columns = [
        "age",
        "income",
        "tenure_months",
        "num_products",
        "has_credit_card",
        "is_active",
        "balance",
        "num_transactions_30d",
        "income_per_age",
        "balance_per_product",
        "is_long_tenure",
    ]
    params_path = Path(os.environ.get("PARAMS_PATH", "params.yaml"))
    columns = default_columns
    if params_path.is_file():
        columns = yaml.safe_load(params_path.read_text(encoding="utf-8")).get(
            "features", default_columns
        )
    return pd.DataFrame(rows)[columns]


def _predict(records: list[PredictionRequest]) -> list[dict]:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model is not loaded; run dvc repro first.")
    features = _features(records)
    probabilities = MODEL.predict_proba(features)[:, 1]
    PREDICTIONS.inc(len(records))
    return [
        {"customer_id": record.customer_id, "churn_probability": float(probability), "churn_prediction": int(probability >= 0.5)}
        for record, probability in zip(records, probabilities, strict=True)
    ]


@asynccontextmanager
async def lifespan(_: FastAPI):
    global MODEL
    model_path = Path(os.environ.get("MODEL_PATH", "models/churn_model.pkl"))
    try:
        MODEL = joblib.load(model_path) if model_path.is_file() else None
    except Exception:
        logger.exception("Could not load model from %s", model_path)
        MODEL = None
    yield
    MODEL = None


app = FastAPI(title="Churn prediction API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model is not loaded; run dvc repro first.")
    return {"status": "ok", "model_loaded": True}


@app.post("/predict")
def predict(record: PredictionRequest) -> dict:
    with LATENCY.time():
        return _predict([record])[0]


@app.post("/predict/batch")
def predict_batch(batch: BatchPredictionRequest) -> dict:
    with LATENCY.time():
        return {"predictions": _predict(batch.records)}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)