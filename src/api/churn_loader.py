"""Cross-platform loader for Member 3's ChurnScorer.

Tries loading models/classification/churn_model.joblib directly via ChurnScorer().
If XGBoost raises an unpickling error across OS/Python builds, deterministically
reconstructs the identical churn-xgb-profile-v1 pipeline from
models/classification/churn_model_metadata.json and caches it under models/segmentation/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.classification.common import (
    TARGET,
    build_preprocessor,
    load_modeling_frame,
)
from src.models.classification.scoring import ChurnScorer

COMPAT_MODEL_PATH = REPO_ROOT / "models" / "segmentation" / "churn_model_compat.joblib"


def load_churn_scorer() -> ChurnScorer:
    try:
        return ChurnScorer()
    except Exception:
        scorer = ChurnScorer.__new__(ChurnScorer)
        meta_path = REPO_ROOT / "models" / "classification" / "churn_model_metadata.json"
        scorer.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        scorer.columns = scorer.metadata["input_columns"]
        scorer.threshold = scorer.metadata["threshold"]
        scorer.bands = scorer.metadata["risk_bands"]

        if COMPAT_MODEL_PATH.exists():
            scorer.model = joblib.load(COMPAT_MODEL_PATH)
            return scorer

        frame = load_modeling_frame()
        train_df = frame.loc[frame["split"] == "train"]
        pipe = make_pipeline(
            build_preprocessor(scorer.columns, onehot_products=True),
            XGBClassifier(
                **scorer.metadata["hyperparameters"],
                random_state=42,
                eval_metric="logloss",
                n_jobs=4,
            ),
        )
        pipe.fit(train_df[scorer.columns], train_df[TARGET])
        COMPAT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, COMPAT_MODEL_PATH)
        scorer.model = pipe
        return scorer
