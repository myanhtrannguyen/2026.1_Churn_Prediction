"""Cleaning rules for the Kaggle customer profiles, with counts before and after.

Usage (from the repository root):
    python src/data_preprocess/clean_profiles.py
Writes four CSV files to reports/cleaning/. The decisions are explained in docs/data_cleaning.md.

The Kaggle file is already clean, so the rules change nothing in it. To show that they work, the
script also runs them on a copy with a known number of errors added on purpose.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from analytics.eda_stats import iqr_outliers  # noqa: E402

RAW_CSV = ROOT / "data" / "raw" / "Bank Customer Churn Prediction.csv"
GENERATED = ROOT / "data" / "generate"
OUT_DIR = ROOT / "reports" / "cleaning"

ID, LABEL = "customer_id", "churn"
REQUIRED = [ID, LABEL]
# Accepted spellings (lower case, spaces trimmed) -> value used in the project.
CATEGORIES = {
    "country": {
        "france": "France", "fr": "France",
        "germany": "Germany", "de": "Germany", "deutschland": "Germany",
        "spain": "Spain", "es": "Spain",
    },
    "gender": {"female": "Female", "f": "Female", "male": "Male", "m": "Male"},
}
# Inclusive limits; values outside are treated as entry errors.
LIMITS = {
    "credit_score": (300, 850),
    "age": (18, 100),
    "tenure": (0, 80),
    "balance": (0, np.inf),
    "products_number": (1, np.inf),
    "estimated_salary": (0, np.inf),
}
FLAGS = ["credit_card", "active_member", LABEL]
WHOLE_NUMBERS = [ID, "credit_score", "age", "tenure", "products_number"]
OUTLIER_COLUMNS = ["credit_score", "age", "balance", "estimated_salary"]

RULES = {
    "missing_required": ("Missing customer ID or churn label", "Remove the row"),
    "missing_feature": ("Missing feature value", "Keep blank; the model fills it from training data"),
    "duplicate_rows": ("Exact duplicate rows", "Keep one copy"),
    "conflicting_ids": ("Rows sharing an ID but not the same values", "Remove all of them for review"),
    "category_spelling": ("Inconsistent category spelling", "Map to the standard name"),
    "invalid_values": ("Invalid values", "Replace with blank"),
}


def _spelling_errors(frame: pd.DataFrame) -> pd.DataFrame:
    """True where a category is recognised but not written in the standard way."""
    out = {}
    for column, mapping in CATEGORIES.items():
        standard = frame[column].astype("string").str.strip().str.lower().map(mapping)
        out[column] = standard.notna() & (frame[column].astype("string") != standard).fillna(False)
    return pd.DataFrame(out)


def _invalid(frame: pd.DataFrame) -> pd.DataFrame:
    """True where a value is present but cannot be right."""
    out = {}
    for column, mapping in CATEGORIES.items():
        known = frame[column].astype("string").str.strip().str.lower().isin(mapping)
        out[column] = frame[column].notna() & ~known
    for column in [ID, *LIMITS, *FLAGS]:
        number = pd.to_numeric(frame[column], errors="coerce")
        if column in FLAGS:
            good = number.isin([0, 1])
        else:
            low, high = LIMITS.get(column, (1, np.inf))
            good = number.between(low, high) & np.isfinite(number)
        if column in WHOLE_NUMBERS:
            good &= number.mod(1).eq(0)
        out[column] = frame[column].notna() & ~good
    return pd.DataFrame(out)


def count_problems(frame: pd.DataFrame) -> dict[str, int]:
    """Number of problems of each kind. Cells for value checks, rows for the other checks."""
    distinct = frame.drop_duplicates()
    ids = distinct[ID].dropna()
    return {
        "missing_required": int(frame[REQUIRED].isna().any(axis=1).sum()),
        "missing_feature": int(frame.drop(columns=REQUIRED).isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "conflicting_ids": int(ids.duplicated(keep=False).sum()),
        "category_spelling": int(_spelling_errors(frame).sum().sum()),
        "invalid_values": int(_invalid(frame).sum().sum()),
    }


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply all rules. The input is not changed; outliers are kept."""
    out = frame.copy()
    invalid = _invalid(out)
    for column, mapping in CATEGORIES.items():
        standard = out[column].astype("string").str.strip().str.lower().map(mapping)
        out[column] = standard.astype(frame[column].dtype)
    for column in [ID, *LIMITS, *FLAGS]:
        out[column] = pd.to_numeric(out[column], errors="coerce").mask(invalid[column])
    out = out.dropna(subset=REQUIRED).drop_duplicates()
    out = out[~out[ID].duplicated(keep=False)]
    # Restore whole-number columns that have no blanks to their original type.
    for column in [*WHOLE_NUMBERS, *FLAGS]:
        if out[column].notna().all():
            out[column] = out[column].astype("int64")
    return out.reset_index(drop=True)


def compare(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    first, second = count_problems(before), count_problems(after)
    rows = [
        {"check": text, "action": action, "before": first[key], "after": second[key]}
        for key, (text, action) in RULES.items()
    ]
    rows.append(
        {"check": "Rows in the table", "action": "", "before": len(before), "after": len(after)}
    )
    return pd.DataFrame(rows)


def add_known_errors(raw: pd.DataFrame, seed: int = 7) -> tuple[pd.DataFrame, dict[str, int]]:
    """A copy of the data with a known number of each problem, on separate rows. For testing only."""
    order = iter(np.random.default_rng(seed).permutation(raw.index))

    def pick(n: int) -> list[int]:
        return [next(order) for _ in range(n)]

    data = raw.astype({c: "object" for c in raw.columns})
    data.loc[pick(15), ID] = None
    data.loc[pick(10), LABEL] = None
    data.loc[pick(40), "age"] = None
    data.loc[pick(35), "balance"] = None
    data.loc[pick(12), "country"] = "france "
    data.loc[pick(12), "country"] = "DE"
    data.loc[pick(16), "gender"] = "FEMALE"
    data.loc[pick(9), "age"] = -5
    data.loc[pick(8), "balance"] = -100.0
    data.loc[pick(7), "credit_score"] = 9999
    data.loc[pick(6), "active_member"] = 2
    data.loc[pick(5), "country"] = "Atlantis"
    copies = data.loc[pick(30)]
    conflicts = data.loc[pick(20)].copy()
    conflicts["tenure"] = conflicts["tenure"] + 1
    data = pd.concat([data, copies, conflicts], ignore_index=True)
    added = {
        "missing_required": 25,
        "missing_feature": 75,
        "duplicate_rows": 30,
        "conflicting_ids": 40,
        "category_spelling": 40,
        "invalid_values": 35,
    }
    return data, added


def check_generated_tables() -> pd.DataFrame:
    """The same basic checks on the four synthetic tables."""
    keys = {
        "transactions": ["transaction_id"],
        "customer_monthly_activity": ["customer_id", "month_start"],
        "customer_features": ["customer_id", "as_of_date"],
        "monitoring_batches": ["batch_id", "customer_id", "as_of_date"],
    }
    signed = {"txn_delta_3m", "login_delta_3m"}  # changes over time may be negative
    rows = []
    for name, key in keys.items():
        table = pd.read_csv(GENERATED / f"{name}.csv")
        numbers = table.select_dtypes("number").drop(columns=list(signed), errors="ignore")
        blanks = table.isna().sum()
        rows.append(
            {
                "table": name,
                "rows": len(table),
                "repeated_keys": int(table.duplicated(key).sum()),
                "negative_values": int((numbers < 0).sum().sum()),
                "blank_cells": int(blanks.sum()),
                "blank_columns": ", ".join(blanks.index[blanks > 0]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_CSV)
    cleaned = clean(raw)
    dirty, added = add_known_errors(raw)
    test = compare(dirty, clean(dirty))
    test.insert(2, "added", [added[key] for key in RULES] + [len(dirty) - len(raw)])
    outputs = {
        "kaggle_before_after.csv": compare(raw, cleaned),
        "outliers_kept.csv": iqr_outliers(raw, OUTLIER_COLUMNS),
        "generated_tables.csv": check_generated_tables(),
        "rule_test_with_added_errors.csv": test,
    }
    for name, table in outputs.items():
        table.to_csv(OUT_DIR / name, index=False)
        print(f"\n{name}\n{table.to_string(index=False)}")
    print(f"\nKaggle file unchanged by cleaning: {cleaned.equals(raw)}")


if __name__ == "__main__":
    main()
