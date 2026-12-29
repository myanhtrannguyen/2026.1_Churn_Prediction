"""Check that a running API gives the same scores as the offline model.

Usage (from the repository root):
    python src/api/check_deployment.py https://your-api.onrender.com

Sends the 2,000 test customers to the API and compares the answers with
reports/classification/model_test_scores.csv. Exits with an error if anything differs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 1e-5
BATCH_SIZE = 500


def _metadata() -> dict[str, Any]:
    path = REPO_ROOT / "models" / "classification" / "churn_model_metadata.json"
    return json.loads(path.read_text(encoding="utf-8"))


def expected_scores() -> pd.Series:
    """Offline test scores of the delivered model, indexed by customer_id."""
    scores = pd.read_csv(REPO_ROOT / "reports" / "classification" / "model_test_scores.csv")
    model = _metadata()["model"]
    wanted = (
        (scores["model"] == model["model"])
        & (scores["treatment"].fillna("none") == model["treatment"])
        & (scores["feature_set"] == model["feature_set"])
    )
    return scores[wanted].set_index("customer_id")["score"]


def records_for_test_customers() -> list[dict[str, Any]]:
    """The test customers as API records (blanks as None)."""
    features = pd.read_csv(REPO_ROOT / "data" / "generate" / "customer_features.csv")
    rows = features[features["customer_id"].isin(expected_scores().index)]
    return json.loads(rows.to_json(orient="records"))


def compare(results: list[dict[str, Any]], expected: pd.Series) -> dict[str, Any]:
    answers = pd.DataFrame(results).set_index("customer_id")
    offline = expected.reindex(answers.index)
    if offline.isna().any() or len(answers) != len(expected):
        raise ValueError("The API did not answer for exactly the test customers")
    return {
        "customers": len(answers),
        "largest_difference": float((answers["churn_probability"] - offline).abs().max()),
        "different_flags": int(
            (answers["predicted_churn"] != (offline >= _metadata()["threshold"])).sum()
        ),
        "versions": sorted(answers["model_version"].unique()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="Base address of the API")
    url = parser.parse_args().url.rstrip("/")

    start = time.monotonic()
    health = requests.get(f"{url}/health", timeout=180)
    health.raise_for_status()
    print(f"/health answered in {time.monotonic() - start:.1f} s: {health.json()}")

    records, results = records_for_test_customers(), []
    for i in range(0, len(records), BATCH_SIZE):
        reply = requests.post(
            f"{url}/predict", json={"records": records[i : i + BATCH_SIZE]}, timeout=180
        )
        reply.raise_for_status()
        results += reply.json()["results"]
    report = compare(results, expected_scores())
    print(report)
    same = (
        report["largest_difference"] <= TOLERANCE
        and report["different_flags"] == 0
        and report["versions"] == [_metadata()["model_version"]]
    )
    print("PASS: the API matches the offline model" if same else "FAIL: the API differs")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
