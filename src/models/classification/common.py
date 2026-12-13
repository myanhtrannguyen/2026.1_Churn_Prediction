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


# --- Two-stage pipeline that supports resampling (SMOTENC) inside training folds -------------

# 0/1 flags: imputed with the mode, left unscaled, and treated as categorical by SMOTENC so
# synthetic rows never get fractional flags.
BINARY = ["credit_card", "active_member", "has_txn_6m", "has_txn_90d"]
# Low-cardinality categoricals: ordinal-encoded for SMOTENC, then one-hot encoded for the model.
# products_number is non-monotonic in churn (lowest at 2, highest at 3-4), so it is one-hot too.
ONEHOT = ["country", "gender", "products_number"]


def build_model_pipeline(columns: list[str], estimator, sampler=None):
    """impute/ordinal-encode -> [optional sampler] -> scale/one-hot -> estimator.

    Every step, including the sampler, is fitted on training data only. imblearn's Pipeline
    applies the sampler during fit and skips it at predict time, so validation, test and
    inference rows are never resampled.
    """
    from imblearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder

    onehot = [c for c in columns if c in ONEHOT]
    binary = [c for c in columns if c in BINARY]
    continuous = [c for c in columns if c not in onehot and c not in binary]
    n_cont, n_bin, n_cat = len(continuous), len(binary), len(onehot)

    stage1 = ColumnTransformer([
        ("continuous", SimpleImputer(strategy="median"), continuous),
        ("binary", SimpleImputer(strategy="most_frequent"), binary),
        ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), onehot),
    ])
    # stage1 output column order: continuous | binary | categorical
    cont_idx = list(range(n_cont))
    bin_idx = list(range(n_cont, n_cont + n_bin))
    cat_idx = list(range(n_cont + n_bin, n_cont + n_bin + n_cat))
    stage2 = ColumnTransformer([
        ("continuous", StandardScaler(), cont_idx),
        ("binary", "passthrough", bin_idx),
        # unknown_value=-1 from stage1 is unseen here and maps to all-zero indicators
        ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_idx),
    ])

    if sampler is None:
        # Plain sklearn Pipeline (same behavior) so saved models without SMOTE don't need imblearn.
        from sklearn.pipeline import Pipeline as SkPipeline
        return SkPipeline([("impute_encode", stage1), ("scale_onehot", stage2), ("model", estimator)])
    return Pipeline([
        ("impute_encode", stage1),
        ("resample", sampler(categorical_features=bin_idx + cat_idx)),
        ("scale_onehot", stage2),
        ("model", estimator),
    ])
