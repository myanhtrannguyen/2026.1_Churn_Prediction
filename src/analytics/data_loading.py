"""Load the Kaggle profiles and the generated behaviour tables, joined by customer_id."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analytics.config import GENERATED_DIR, RAW_CSV

RAW_COLUMNS = (
    "customer_id",
    "credit_score",
    "country",
    "gender",
    "age",
    "tenure",
    "balance",
    "products_number",
    "credit_card",
    "active_member",
    "estimated_salary",
    "churn",
)
GENERATED_TABLES = (
    "transactions",
    "customer_monthly_activity",
    "customer_features",
    "monitoring_batches",
)
# Generated customer_features columns that are simulated (everything not in the Kaggle profile).
SIMULATED_FEATURES = (
    "recency_days",
    "has_txn_6m",
    "frequency_90d",
    "monetary_90d_cents",
    "has_txn_90d",
    "mobile_share_90d",
    "branch_share_90d",
    "atm_share_90d",
    "txn_delta_3m",
    "login_delta_3m",
    "logins_last_month",
    "logins_3m",
    "complaints_3m",
)


def find_generated_dir(root: Path = GENERATED_DIR) -> Path:
    """Return the newest complete generated run (a `run-*` subfolder or `root` itself)."""
    candidates = [root, *sorted(root.glob("run-*"))]
    complete = [p for p in candidates if all((p / f"{t}.csv").exists() for t in GENERATED_TABLES)]
    if not complete:
        raise FileNotFoundError(f"No complete generated run found under {root}")

    def newest_file_time(run: Path) -> float:
        return max((run / f"{t}.csv").stat().st_mtime for t in GENERATED_TABLES)

    return max(complete, key=newest_file_time)


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Kaggle profiles with churn label; validates keys and the binary label."""
    raw = pd.read_csv(path)
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    if not raw["customer_id"].is_unique:
        raise ValueError("customer_id must be unique in the raw data")
    if not set(raw["churn"].unique()) <= {0, 1}:
        raise ValueError("churn must be 0/1")
    return raw


def load_generated(run_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """All four generated tables, with dates parsed."""
    run = Path(run_dir) if run_dir else find_generated_dir()
    tables = {name: pd.read_csv(run / f"{name}.csv") for name in GENERATED_TABLES}
    date_columns = {
        "transactions": "transaction_date",
        "customer_monthly_activity": "month_start",
        "customer_features": "as_of_date",
        "monitoring_batches": "as_of_date",
    }
    for name, column in date_columns.items():
        tables[name][column] = pd.to_datetime(tables[name][column])
    return tables


def customer_frame(raw: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: Kaggle profile + churn + simulated behaviour features."""
    behaviour = features[["customer_id", *SIMULATED_FEATURES]]
    return raw.merge(behaviour, on="customer_id", how="left", validate="one_to_one")
