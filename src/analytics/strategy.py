"""Retention strategy tables: persona by risk band on the held-out test customers.

Usage (from the repository root):
    python src/analytics/strategy.py
Writes three CSV files to reports/strategy/. The recommendations are in
docs/business/retention_strategy.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from analytics import kpi  # noqa: E402
from analytics.data_loading import load_raw  # noqa: E402
from analytics.eda_stats import SMALL_GROUP, wilson_interval  # noqa: E402
from src.api.action_policy import action_for, load_policy  # noqa: E402
from src.api.check_deployment import expected_scores  # noqa: E402
from src.models.segmentation.scoring import SegmentationScorer  # noqa: E402

OUT_DIR = ROOT / "reports" / "strategy"
METADATA = ROOT / "models" / "classification" / "churn_model_metadata.json"
BANDS = ("low", "medium", "high")


def scored_test_customers() -> pd.DataFrame:
    """The 2,000 test customers with score, risk band, persona, churn label and estimated value."""
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    features = pd.read_csv(ROOT / "data" / "generate" / "customer_features.csv")
    frame = features.merge(expected_scores().rename("score").reset_index(), on="customer_id")
    frame = frame.merge(load_raw()[["customer_id", "churn"]], on="customer_id", validate="1:1")
    segments = SegmentationScorer().score_frame(frame)
    frame["segment"], frame["persona"] = segments["segment"], segments["persona"]

    edges = metadata["risk_bands"]
    frame["risk_band"] = "low"
    frame.loc[frame["score"] >= edges["medium"][0], "risk_band"] = "medium"
    frame.loc[frame["score"] >= edges["high"][0], "risk_band"] = "high"

    params = kpi.EconomicsParams.from_case("base")
    margin = kpi.annual_margin(frame["balance"], frame["products_number"], params)
    frame["clv_eur"] = kpi.clv(margin, metadata["threshold_rule"]["clv_churn_rate"], params)
    frame["cost_eur"] = kpi.contact_cost_eur(margin, params)
    frame["break_even"] = kpi.break_even_probability(frame["clv_eur"], frame["cost_eur"], params)
    return frame


def persona_risk_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Size, observed churn and action for each of the nine persona and risk combinations."""
    policy = load_policy()
    rows = []
    for (segment, persona), group in frame.groupby(["segment", "persona"]):
        for band in BANDS:
            cell = group[group["risk_band"] == band]
            churned = int(cell["churn"].sum())
            low, high = wilson_interval(churned, len(cell))
            rows.append(
                {
                    "segment": segment,
                    "persona": persona,
                    "risk_band": band,
                    "customers": len(cell),
                    "churned": churned,
                    "churn_rate": churned / len(cell),
                    "ci_low": low,
                    "ci_high": high,
                    "small_group": len(cell) < SMALL_GROUP,
                    "action": action_for(policy, segment, band),
                }
            )
    return pd.DataFrame(rows)


def contact_value(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Value of contacting high-risk customers, for all of them and only where it pays off."""
    params = kpi.EconomicsParams.from_case("base")
    pays_off = frame["score"] >= frame["break_even"]
    policies = {
        "Contact every high-risk customer": frame["score"],
        "Contact only where the offer pays off": frame["score"].where(pays_off, 0.0),
    }
    groups = [("All personas", frame), *frame.groupby("persona")]
    rows = []
    for policy, score in policies.items():
        for persona, group in groups:
            outcome = kpi.campaign_outcome(
                group["churn"],
                score.loc[group.index],
                group["clv_eur"],
                group["cost_eur"],
                threshold,
                params,
            )
            rows.append({"policy": policy, "persona": persona, **outcome})
    out = pd.DataFrame(rows).drop(columns=["threshold", "flagged_share"])
    return out.rename(columns={"flagged": "contacted"})


def persona_churn(frame: pd.DataFrame) -> pd.DataFrame:
    """Observed churn per persona on the test customers, with a 95% interval."""
    rows = []
    for persona, group in frame.groupby("persona"):
        low, high = wilson_interval(int(group["churn"].sum()), len(group))
        rows.append(
            {
                "persona": persona,
                "customers": len(group),
                "churn_rate": group["churn"].mean(),
                "ci_low": low,
                "ci_high": high,
                "high_risk_share": (group["risk_band"] == "high").mean(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    threshold = json.loads(METADATA.read_text(encoding="utf-8"))["threshold"]
    frame = scored_test_customers()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {
        "persona_risk_matrix.csv": persona_risk_matrix(frame),
        "contact_value.csv": contact_value(frame, threshold),
        "persona_churn.csv": persona_churn(frame),
    }
    for name, table in tables.items():
        table.round(4).to_csv(OUT_DIR / name, index=False)
        print(f"\n{name}\n{table.drop(columns='action', errors='ignore').round(3).to_string()}")


if __name__ == "__main__":
    main()
