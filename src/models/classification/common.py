"""Shared paths, feature lists, data loading and preprocessing for churn classification."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_PATH = REPO_ROOT / "data" / "raw" / "Bank Customer Churn Prediction.csv"
GENERATED_DIR = REPO_ROOT / "data" / "generate"
FEATURES_PATH = GENERATED_DIR / "customer_features.csv"
METADATA_PATH = GENERATED_DIR / "run_metadata.json"
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits.csv"
REPORTS_DIR = REPO_ROOT / "reports" / "classification"

ID_COLUMN = "customer_id"
TARGET = "churn"
CATEGORICAL = ["country", "gender"]

# Original Kaggle profile fields. Everything else in model_input_columns is simulated behavior.
PROFILE_FEATURES = [
    "credit_score", "country", "gender", "age", "tenure", "balance",
    "products_number", "credit_card", "active_member", "estimated_salary",
]


def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text())


def model_input_columns() -> list[str]:
    """Frozen predictor list from the generator manifest (excludes IDs, target, as_of_date, batch_id)."""
    columns = load_metadata()["model_input_columns"]
    forbidden = {ID_COLUMN, TARGET, "as_of_date", "batch_id"}
    assert not forbidden & set(columns), f"Forbidden columns in model inputs: {forbidden & set(columns)}"
    return columns


def feature_sets() -> dict[str, list[str]]:
    full = model_input_columns()
    assert set(PROFILE_FEATURES) <= set(full)
    return {"profile_only": PROFILE_FEATURES, "profile_plus_behavior": full}


def load_labels() -> pd.Series:
    raw = pd.read_csv(RAW_PATH, usecols=[ID_COLUMN, TARGET])
    assert raw[ID_COLUMN].is_unique
    return raw.set_index(ID_COLUMN)[TARGET]


def load_modeling_frame() -> pd.DataFrame:
    """Customer features at t0 joined to Kaggle churn labels and the published split, indexed by customer_id."""
    features = pd.read_csv(FEATURES_PATH).set_index(ID_COLUMN)
    splits = pd.read_csv(SPLITS_PATH).set_index(ID_COLUMN)
    frame = features.join(load_labels(), how="left", validate="one_to_one")
    frame = frame.join(splits[["split"]], how="left", validate="one_to_one")
    assert frame[TARGET].notna().all(), "Every feature row needs a churn label"
    assert frame["split"].notna().all(), "Every feature row needs a split assignment"
    return frame


def build_preprocessor(columns: list[str], onehot_products: bool = True) -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding; fitted only on training data inside a Pipeline.

    products_number has a non-monotonic churn pattern (lowest at 2, highest at 3-4), so by default
    it is one-hot encoded instead of treated as a linear numeric feature. Unseen counts at inference
    map to all-zero indicators (handle_unknown="ignore").
    """
    categorical_names = CATEGORICAL + (["products_number"] if onehot_products else [])
    categorical = [c for c in columns if c in categorical_names]
    numeric = [c for c in columns if c not in categorical_names]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
