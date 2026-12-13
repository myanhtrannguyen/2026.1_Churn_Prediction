"""Segmentation inference scorer for the prediction API (Member 4).

Usage:
    from src.models.segmentation.scoring import SegmentationScorer
    scorer = SegmentationScorer()
    scorer.score([{"recency_days": 5, "frequency_90d": 20, ...}])
    -> [{"segment": 0, "persona": "...", "suggested_action": "..."}]
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "models" / "segmentation"


class SegmentationScorer:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR):
        model_dir = Path(model_dir)
        self.pipeline = joblib.load(model_dir / "segmentation_pipeline.joblib")
        self.metadata = json.loads((model_dir / "segmentation_metadata.json").read_text(encoding="utf-8"))
        self.personas = json.loads((model_dir / "personas.json").read_text(encoding="utf-8"))
        self.columns: list[str] = self.metadata["input_columns"]

    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            raise ValueError("No records to score")
        # Ensure all expected columns exist (fill missing optional behavioral fields with NaN for median imputation)
        work = pd.DataFrame(index=frame.index)
        for col in self.columns:
            if col in frame.columns:
                work[col] = pd.to_numeric(frame[col], errors="coerce")
            else:
                work[col] = float("nan")
        segments = self.pipeline.predict(work[self.columns])
        out = pd.DataFrame({"segment": segments.astype(int)}, index=frame.index)
        out["persona"] = [self.personas[str(int(s))]["persona"] for s in segments]
        out["suggested_action"] = [self.personas[str(int(s))]["suggested_action"] for s in segments]
        return out

    def score(self, records: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
        if isinstance(records, dict):
            records = [records]
        result = self.score_frame(pd.DataFrame.from_records(records))
        return json.loads(result.to_json(orient="records"))
