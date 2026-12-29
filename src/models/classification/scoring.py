"""Churn scoring function for the prediction API (Member 4).

Usage:
    from scoring import ChurnScorer
    scorer = ChurnScorer()                       # loads models/classification/churn_model.*
    scorer.score([{"customer_id": 15634602, "credit_score": 619, "country": "France", ...}])
    -> [{"customer_id": 15634602, "churn_probability": 0.341787, "predicted_churn": true,
         "risk_band": "high", "threshold": 0.2, "model_version": "churn-xgb-profile-v1"}]

Input contract: one record per customer with every column in metadata["input_columns"].
Extra columns (behavior features, as_of_date, batch_id, churn) are ignored. recency-style blanks
are imputed, but profile fields must be present and valid; invalid records raise ValueError.
The fitted pipeline needs only scikit-learn, xgboost, pandas and joblib (no project code).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[3] / "models" / "classification"

NUMERIC_RANGES = {  # sanity ranges for staff-entered or API records
    "credit_score": (300, 900), "age": (18, 120), "tenure": (0, 60), "balance": (0, math.inf),
    "products_number": (1, 10), "estimated_salary": (0, math.inf),
}


class ChurnScorer:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR):
        model_dir = Path(model_dir)
        self.model = joblib.load(model_dir / "churn_model.joblib")
        self.metadata = json.loads((model_dir / "churn_model_metadata.json").read_text())
        self.columns: list[str] = self.metadata["input_columns"]
        self.threshold: float = self.metadata["threshold"]
        self.bands: dict[str, list[float]] = self.metadata["risk_bands"]

    def risk_band(self, probability: float) -> str:
        if probability >= self.bands["high"][0]:
            return "high"
        if probability >= self.bands["medium"][0]:
            return "medium"
        return "low"

    def validate(self, frame: pd.DataFrame) -> None:
        missing = [c for c in self.columns if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        errors = []
        for column, allowed in self.metadata["categorical_values"].items():
            if column in NUMERIC_RANGES:
                continue
            bad = frame.loc[~frame[column].isin(allowed), column]
            if not bad.empty:
                errors.append(f"{column}: unexpected values {sorted(map(str, bad.unique()))}, allowed {allowed}")
        for column in self.metadata["binary_columns"]:
            bad = frame.loc[~frame[column].isin([0, 1]), column]
            if not bad.empty:
                errors.append(f"{column}: must be 0 or 1, got {sorted(map(str, bad.unique()))}")
        for column, (low, high) in NUMERIC_RANGES.items():
            if column not in self.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce")
            bad = values.isna() | (values < low) | (values > high)
            if bad.any():
                errors.append(f"{column}: must be a number in [{low}, {high}], got {frame.loc[bad, column].tolist()[:5]}")
        if errors:
            raise ValueError("Invalid input records: " + "; ".join(errors))

    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            raise ValueError("No records to score")
        self.validate(frame)
        probabilities = self.model.predict_proba(frame[self.columns])[:, 1]
        out = pd.DataFrame({"churn_probability": probabilities}, index=frame.index)
        if "customer_id" in frame.columns:
            out.insert(0, "customer_id", frame["customer_id"].to_numpy())
        out["predicted_churn"] = out["churn_probability"] >= self.threshold
        out["risk_band"] = out["churn_probability"].map(self.risk_band)
        out["threshold"] = self.threshold
        out["model_version"] = self.metadata["model_version"]
        return out

    def score(self, records: list[dict] | dict) -> list[dict]:
        """JSON-friendly scoring for the API: dict or list of dicts in, list of dicts out."""
        if isinstance(records, dict):
            records = [records]
        result = self.score_frame(pd.DataFrame.from_records(records))
        result["churn_probability"] = result["churn_probability"].astype(float).round(6)
        result["predicted_churn"] = result["predicted_churn"].astype(bool)
        return json.loads(result.to_json(orient="records"))
