"""Smoke tests for the local course API."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.serving.api import app

PAYLOAD = {
    "customer_id": 1,
    "age": 42,
    "income": 60000,
    "tenure_months": 36,
    "num_products": 2,
    "has_credit_card": 1,
    "is_active": 1,
    "balance": 12000,
    "num_transactions_30d": 18,
}


def client_for_model(monkeypatch, tmp_path) -> TestClient:
    model_path = tmp_path / "model.pkl"
    rng = np.random.default_rng(42)
    columns = [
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
    features = pd.DataFrame(rng.normal(size=(80, 11)), columns=columns)
    target = np.tile([0, 1], 40)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=5, random_state=42)),
        ]
    ).fit(features, target)
    joblib.dump(model, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    return TestClient(app)


def test_health_and_single_prediction(monkeypatch, tmp_path):
    with client_for_model(monkeypatch, tmp_path) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
        response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["customer_id"] == PAYLOAD["customer_id"]
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] in (0, 1)


def test_batch_and_metrics(monkeypatch, tmp_path):
    with client_for_model(monkeypatch, tmp_path) as client:
        before_text = client.get("/metrics").text
        before_line = next(
            line for line in before_text.splitlines()
            if line.startswith("prediction_requests_total ")
        )
        response = client.post("/predict/batch", json={"records": [PAYLOAD, PAYLOAD]})
        metrics = client.get("/metrics")
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
    assert metrics.status_code == 200
    after_line = next(
        line for line in metrics.text.splitlines()
        if line.startswith("prediction_requests_total ")
    )
    assert float(after_line.split()[-1]) == float(before_line.split()[-1]) + 2


@pytest.mark.parametrize("age", [10, 91])
def test_invalid_request_is_rejected(monkeypatch, tmp_path, age):
    with client_for_model(monkeypatch, tmp_path) as client:
        invalid = {**PAYLOAD, "age": age}
        response = client.post("/predict", json=invalid)
    assert response.status_code == 422


def test_health_returns_503_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pkl"))
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert "run dvc repro first" in response.json()["detail"]