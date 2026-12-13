"""Unified FastAPI prediction service combining Churn Classification (M3) and Segmentation (M4).

Endpoints (matching src/app/api_client.py):
    GET  /health  -> {"status": "ok", "model_version": ..., "segmentation_version": ...}
    POST /predict -> {"records": [...]} -> {"results": [...]}
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.churn_loader import load_churn_scorer
from src.models.classification.scoring import ChurnScorer
from src.models.segmentation.scoring import SegmentationScorer

app = FastAPI(
    title="Digital Bank Churn & Segmentation API",
    version="1.0.0",
    description="Combined churn classification (Member 3) and customer persona segmentation (Member 4).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_churn_scorer: ChurnScorer | None = None
_seg_scorer: SegmentationScorer | None = None


def get_scorers() -> tuple[ChurnScorer, SegmentationScorer]:
    global _churn_scorer, _seg_scorer
    if _churn_scorer is None:
        _churn_scorer = load_churn_scorer()
    if _seg_scorer is None:
        _seg_scorer = SegmentationScorer()
    return _churn_scorer, _seg_scorer


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1, description="Customer records to score")


@app.get("/health")
def health() -> dict[str, Any]:
    churn_scorer, seg_scorer = get_scorers()
    return {
        "status": "ok",
        "model_version": churn_scorer.metadata["model_version"],
        "segmentation_version": seg_scorer.metadata["model_version"],
        "mock": False,
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, list[dict[str, Any]]]:
    churn_scorer, seg_scorer = get_scorers()
    try:
        churn_results = churn_scorer.score(request.records)
        seg_results = seg_scorer.score(request.records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    merged: list[dict[str, Any]] = []
    for churn_row, seg_row in zip(churn_results, seg_results, strict=True):
        merged.append({**churn_row, **seg_row})
    return {"results": merged}
