"""End-to-end tests for Member 4's SegmentationScorer and unified FastAPI service."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import churn_loader
from src.api.action_policy import action_for, load_policy
from src.api.check_deployment import compare, expected_scores, records_for_test_customers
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


def test_root_redirects_to_documentation():
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 307 and resp.headers["location"] == "/docs"


def test_policy_has_nine_different_actions():
    policy = load_policy()
    personas = json.loads(
        (churn_loader.REPO_ROOT / "models/segmentation/personas.json").read_text()
    )
    assert set(policy) == set(personas)
    texts = [action_for(policy, int(s), band) for s in policy for band in ("low", "medium", "high")]
    assert len(set(texts)) == 9
    for segment in policy:
        assert "offer" in policy[segment]["high"]
        assert "No offer yet" in policy[segment]["medium"]


def test_action_depends_on_risk_and_persona():
    records = records_for_test_customers()
    results = client.post("/predict", json={"records": records}).json()["results"]
    policy = load_policy()
    for row in results:
        assert row["suggested_action"] == policy[str(row["segment"])][row["risk_band"]]
    assert {(r["segment"], r["risk_band"]) for r in results} == {
        (s, b) for s in range(3) for b in ("low", "medium", "high")
    }


def test_api_scores_equal_offline_scores():
    results = client.post("/predict", json={"records": records_for_test_customers()}).json()[
        "results"
    ]
    report = compare(results, expected_scores())
    assert report["customers"] == 2000
    assert report["largest_difference"] <= 1e-6
    assert report["different_flags"] == 0


def _broken(*args, **kwargs):
    raise OSError("cannot load")


def test_broken_model_is_not_replaced_silently(monkeypatch):
    monkeypatch.setattr(churn_loader, "ChurnScorer", _broken)
    monkeypatch.delenv("ALLOW_COMPAT_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="could not be loaded"):
        churn_loader.load_churn_scorer()


def test_compatibility_model_has_its_own_version_name(monkeypatch):
    from src.models.classification.scoring import ChurnScorer

    def fail(self, *args, **kwargs):
        raise OSError("cannot load")

    monkeypatch.setattr(ChurnScorer, "__init__", fail)
    monkeypatch.setenv("ALLOW_COMPAT_MODEL", "1")
    scorer = churn_loader.load_churn_scorer()
    assert scorer.metadata["model_version"] == "churn-xgb-profile-v1-compat"
    assert scorer.score([_sample_customer()])[0]["model_version"].endswith("-compat")
