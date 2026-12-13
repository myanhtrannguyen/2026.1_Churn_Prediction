"""Single source of truth for paths, business assumptions and chart styling.

Every business input that is *not* observed in the data lives here, tagged as an
estimate, so that docs/business/kpi_definitions.md and the code never disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = REPO_ROOT / "data" / "raw" / "Bank Customer Churn Prediction.csv"
GENERATED_DIR = REPO_ROOT / "data" / "generate"
EDA_DIR = REPO_ROOT / "reports" / "eda"
FIGURES_DIR = EDA_DIR / "figures"
TABLES_DIR = EDA_DIR / "tables"

# Provenance tags printed on every chart (R7).
OBSERVED = "Observed (Kaggle)"
SIMULATED = "Simulated (generator v1.0.0)"


@dataclass(frozen=True)
class Assumption:
    """One estimated business input with a low / base / high range."""

    name: str
    unit: str
    low: float
    base: float
    high: float
    rationale: str

    def at(self, case: str) -> float:
        return {"low": self.low, "base": self.base, "high": self.high}[case]


# All values below are ESTIMATES chosen for a mid-size European retail digital bank.
# They are not observed in the Kaggle data. Sources and cross-checks are in docs/business/kpi_definitions.md (section 3).
# Case "low" / "high" refers to the value of the number, not to a favourable outcome.
ASSUMPTIONS: dict[str, Assumption] = {
    a.name: a
    for a in (
        Assumption(
            "net_interest_margin",
            "share of balance per year",
            0.010,
            0.020,
            0.030,
            "ECB: euro-area bank NIM about 1.5% (significant) to 1.9% (smaller), country range 0.9-3.4%; see kpi_definitions.md [S1, S2].",
        ),
        Assumption(
            "fee_per_product",
            "EUR per product per year",
            15.0,
            30.0,
            50.0,
            "Team estimate; PwC Strategy& implies higher fee income per customer, so this is conservative [S5].",
        ),
        Assumption(
            "horizon_years",
            "years",
            3.0,
            5.0,
            7.0,
            "Modelling choice; no standard value in the literature [S8]. Covered by sensitivity.",
        ),
        Assumption(
            "discount_rate",
            "per year",
            0.08,
            0.10,
            0.12,
            "EU bank ROE about 9.5% and cost of equity mostly above 10% (ECB, EBA) [S3, S4].",
        ),
        Assumption(
            "contact_cost",
            "EUR per contacted customer",
            2.0,
            5.0,
            10.0,
            "Below published assisted-contact costs of 8-30 USD [S6]; assumes SMS/app-first contact.",
        ),
        Assumption(
            "offer_cost_share",
            "share of one year of the customer's margin",
            0.10,
            0.20,
            0.30,
            "Team assumption; no direct benchmark found, only indirect context [S9].",
        ),
        Assumption(
            "offer_success_rate",
            "share of would-be churners saved",
            0.15,
            0.30,
            0.45,
            "Team assumption; no public numeric benchmark found [S7]. Calibrate with an A/B test.",
        ),
    )
}

# Annual churn rate used for the CLV retention term. The Kaggle label's observation
# window is unconfirmed (assign.txt, Member 3), so we assume the label is annual.
LABEL_PERIOD_ASSUMPTION = "Kaggle churn label treated as a 12-month outcome (unconfirmed)."

# Chart palette: validated with the dataviz skill's validate_palette script (light surface).
# Two-colour scheme: blue (primary) and crimson red (secondary) pass CVD, normal-vision and 3:1 contrast gates.
# Where a third series is unavoidable, a light tint of the blue is used.
COLORS = {
    "primary": "#257de0",  # slot 1 blue: single-series bars, "retained"
    "secondary": "#e0245e",  # crimson red: second series, "churned", simulated
    "tertiary": "#84b9f3",  # light tint of the primary blue: third series (ATM)
    "neutral": "#9c9c9c",
    "ink": "#191919",
    "ink_muted": "#666666",
    "grid": "#e6e6e6",
    "mid": "#efefef",  # diverging midpoint
    "negative": "#e0245e",  # diverging red pole (same as secondary)
}
SEQUENTIAL_BLUES = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")

# Status colours (fixed, never reused as series colours); always paired with an icon + label.
BAND_COLORS = {"low": "#0aac23", "medium": "#fbb315", "high": "#dc3c3d"}
BAND_ICONS = {"low": "●", "medium": "▲", "high": "■"}
