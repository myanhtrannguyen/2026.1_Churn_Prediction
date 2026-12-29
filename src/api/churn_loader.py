"""Load the churn model for the API.

The delivered model is models/classification/churn_model.joblib. If it cannot be loaded, the API
stops with an error. It must not quietly answer with another model: the older compatibility model
puts 47 of the 2,000 test customers on the other side of the threshold.

For an emergency demo, set ALLOW_COMPAT_MODEL=1 to use the compatibility model. Its version name
then ends in "-compat" in every answer and in /health.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.classification.scoring import ChurnScorer

COMPAT_MODEL_PATH = REPO_ROOT / "models" / "segmentation" / "churn_model_compat.joblib"
METADATA_PATH = REPO_ROOT / "models" / "classification" / "churn_model_metadata.json"


def _load_compat_scorer() -> ChurnScorer:
    scorer = ChurnScorer.__new__(ChurnScorer)
    scorer.model = joblib.load(COMPAT_MODEL_PATH)
    scorer.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    scorer.metadata["model_version"] += "-compat"
    scorer.columns = scorer.metadata["input_columns"]
    scorer.threshold = scorer.metadata["threshold"]
    scorer.bands = scorer.metadata["risk_bands"]
    return scorer


def load_churn_scorer() -> ChurnScorer:
    try:
        return ChurnScorer()
    except Exception as exc:
        if os.environ.get("ALLOW_COMPAT_MODEL") == "1":
            return _load_compat_scorer()
        raise RuntimeError(
            "The churn model could not be loaded. Check that the installed packages match "
            "src/api/requirements.txt. On macOS, XGBoost also needs: brew install libomp"
        ) from exc
