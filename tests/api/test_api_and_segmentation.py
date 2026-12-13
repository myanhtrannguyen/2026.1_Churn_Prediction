"""End-to-end tests for Member 4's SegmentationScorer and unified FastAPI service."""
from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.app.api_client import Prediction

client = TestClient(app)


def _sample_customer() -> dict:
    row = pd.read_csv("data/generate/customer_features.csv", nrows=1).iloc[0].to_dict()
    return row


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mock"] is False
    assert "model_version" in body
    assert "segmentation_version" in body


def test_predict_matches_streamlit_contract():
    sample = _sample_customer()
    resp = client.post("/predict", json={"records": [sample]})
    assert resp.status_code == 200
    body = resp.json()
    assert "results" in body and len(body["results"]) == 1

    # Validate directly against Member 2's Prediction.from_payload contract
    pred = Prediction.from_payload(body["results"][0])
    assert pred.customer_id == int(sample["customer_id"])
    assert 0.0 <= pred.churn_probability <= 1.0
    assert pred.risk_band in ("low", "medium", "high")
    assert pred.segment is not None
    assert isinstance(pred.persona, str) and len(pred.persona) > 0
    assert isinstance(pred.suggested_action, str) and len(pred.suggested_action) > 0


def test_predict_rejects_invalid_record():
    bad = _sample_customer()
    bad["age"] = 10  # below valid [18, 120]
    resp = client.post("/predict", json={"records": [bad]})
    assert resp.status_code == 422
