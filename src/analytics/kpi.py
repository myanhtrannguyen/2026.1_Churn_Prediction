"""Business KPIs and retention economics (pure functions, no I/O).

Definitions are documented in docs/business/kpi_definitions.md. Inputs that are not
observed in the Kaggle data come from `analytics.config.ASSUMPTIONS`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analytics.config import ASSUMPTIONS


@dataclass(frozen=True)
class EconomicsParams:
    """Estimated inputs for CLV and retention economics (see config.ASSUMPTIONS)."""

    net_interest_margin: float
    fee_per_product: float
    horizon_years: float
    discount_rate: float
    contact_cost: float
    offer_cost_share: float
    offer_success_rate: float

    @classmethod
    def from_case(cls, case: str = "base") -> EconomicsParams:
        return cls(**{name: a.at(case) for name, a in ASSUMPTIONS.items()})


def churn_rate(churn: pd.Series) -> float:
    """Share of customers with churn == 1."""
    if len(churn) == 0:
        raise ValueError("churn_rate needs at least one customer")
    return float(churn.mean())


def annual_margin(balance: pd.Series, products: pd.Series, p: EconomicsParams) -> pd.Series:
    """Estimated yearly margin in EUR: balance x net interest margin + products x fee."""
    return balance * p.net_interest_margin + products * p.fee_per_product


def clv(margin: pd.Series, churn: float, p: EconomicsParams) -> pd.Series:
    """Estimated customer lifetime value in EUR.

    Sum over the horizon of margin x (retention / (1 + discount))^t, t = 0..H-1,
    where retention = 1 - churn. A fractional horizon scales the final year.
    """
    if not 0 <= churn < 1:
        raise ValueError("churn must be in [0, 1)")
    q = (1 - churn) / (1 + p.discount_rate)
    whole = int(np.floor(p.horizon_years))
    factor = sum(q**t for t in range(whole)) + (p.horizon_years - whole) * q**whole
    return margin * factor


def contact_cost_eur(margin: pd.Series, p: EconomicsParams) -> pd.Series:
    """Cost of contacting each customer: fixed contact cost + incentive share of annual margin."""
    return p.contact_cost + p.offer_cost_share * margin


def break_even_probability(clv_eur, cost_eur, p: EconomicsParams):
    """Churn probability above which contacting a customer has positive expected value.

    Contact if p_churn x success_rate x CLV > contact cost. Values above 1 mean the
    customer is never worth contacting.
    """
    return cost_eur / (p.offer_success_rate * clv_eur)


def expected_net_value(
    prob: pd.Series, clv_eur: pd.Series, cost_eur: pd.Series, p: EconomicsParams
) -> pd.Series:
    """Expected EUR value of contacting each customer given their churn probability."""
    return prob * p.offer_success_rate * clv_eur - cost_eur


def campaign_outcome(
    y_true: pd.Series,
    score: pd.Series,
    clv_eur: pd.Series,
    cost_eur: pd.Series,
    threshold: float,
    p: EconomicsParams,
) -> dict[str, float]:
    """Outcome of contacting everyone with score >= threshold, judged on observed labels.

    Every contacted true churner is saved with probability `offer_success_rate`
    (expected value, not a simulation); every contact costs `cost_eur`.
    """
    flagged = (score >= threshold).to_numpy()
    y = y_true.to_numpy().astype(bool)
    n_flagged = int(flagged.sum())
    true_pos = int((flagged & y).sum())
    saved = float(p.offer_success_rate * clv_eur.to_numpy()[flagged & y].sum())
    cost = float(cost_eur.to_numpy()[flagged].sum())
    return {
        "threshold": float(threshold),
        "flagged": n_flagged,
        "flagged_share": n_flagged / len(y),
        "precision": true_pos / n_flagged if n_flagged else 0.0,
        "recall": true_pos / int(y.sum()) if y.any() else 0.0,
        "saved_clv_eur": saved,
        "cost_eur": cost,
        "net_value_eur": saved - cost,
        "roi": (saved - cost) / cost if cost else 0.0,
    }


def threshold_curve(
    y_true: pd.Series,
    score: pd.Series,
    clv_eur: pd.Series,
    cost_eur: pd.Series,
    p: EconomicsParams,
    grid=None,
) -> pd.DataFrame:
    """campaign_outcome over a grid of thresholds (default 0.01 steps)."""
    grid = np.round(np.arange(0.0, 1.0, 0.01), 2) if grid is None else grid
    return pd.DataFrame([campaign_outcome(y_true, score, clv_eur, cost_eur, t, p) for t in grid])


def optimal_threshold(curve: pd.DataFrame) -> float:
    """Threshold with the highest net value (first one on ties)."""
    return float(curve.loc[curve["net_value_eur"].idxmax(), "threshold"])


def sensitivity(frame: pd.DataFrame, churn: float) -> pd.DataFrame:
    """Customer value and break-even probability under the low / base / high assumption sets.

    `frame` needs balance and products_number. Each case moves every input at once, so the
    range is a stress test, not a confidence interval.
    """
    rows = []
    for case in ("low", "base", "high"):
        p = EconomicsParams.from_case(case)
        margin = annual_margin(frame["balance"], frame["products_number"], p)
        values = clv(margin, churn, p)
        be = break_even_probability(values, contact_cost_eur(margin, p), p)
        rows.append(
            {
                "case": case,
                "mean_clv_eur": values.mean(),
                "median_clv_eur": values.median(),
                "median_break_even_prob": be.median(),
                "share_ever_worth_contacting": (be < 1).mean(),
            }
        )
    return pd.DataFrame(rows)
