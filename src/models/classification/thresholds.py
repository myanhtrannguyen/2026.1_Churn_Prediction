"""Rules for choosing the operating threshold on validation data.

max_f1_threshold           statistical placeholder: best F1 on validation.
cost_based_threshold       generic rule: maximize expected net value for scalar or per-customer CLV/cost.
business_threshold_curve   Member 2 economics (src/analytics/kpi.py): per-customer CLV and contact cost
                           over a 0.01 probability grid, optionally capped by call-centre capacity.
business_optimal_threshold Member 2's kpi.optimal_threshold on that validation curve.
build_risk_bands           monotonic 3-tier bands (low / medium / high) aligned with the chosen threshold.

Cost model (per customer i the bank contacts):
    value if a churner is contacted     = success_rate * clv_i - contact_cost_i
    value if a non-churner is contacted = -contact_cost_i
    value if nobody is contacted        = 0 (baseline)
So contacting customer i pays off when
    p_i * success_rate * clv_i > contact_cost_i   <=>   p_i > contact_cost_i / (success_rate * clv_i).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analytics import kpi  # noqa: E402
from analytics.kpi import EconomicsParams  # noqa: E402


def max_f1_threshold(y_true, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])


def expected_net_value(
    y_true,
    scores,
    threshold: float,
    clv: float | np.ndarray | pd.Series,
    contact_cost: float | np.ndarray | pd.Series,
    success_rate: float,
) -> float:
    """Expected net value (EUR) on observed labels for contacting everyone with score >= threshold."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    flagged = s >= threshold
    clv_arr = np.broadcast_to(np.asarray(clv, dtype=float), y.shape)
    cost_arr = np.broadcast_to(np.asarray(contact_cost, dtype=float), y.shape)
    saved = success_rate * clv_arr[flagged & y].sum()
    return float(saved - cost_arr[flagged].sum())


def cost_based_threshold(
    y_true,
    scores,
    clv: float | np.ndarray | pd.Series,
    contact_cost: float | np.ndarray | pd.Series,
    success_rate: float,
    max_contact_share: float | None = None,
    grid: np.ndarray | None = None,
) -> float:
    """Threshold that maximizes expected net value on validation.

    Accepts scalar or per-customer arrays for `clv` and `contact_cost`.
    `max_contact_share` optionally caps the share of customers staff can contact (capacity limit).
    """
    scores_arr = np.asarray(scores, dtype=float)
    candidates = np.unique(scores_arr) if grid is None else np.asarray(grid, dtype=float)
    if max_contact_share is not None:
        candidates = np.array([t for t in candidates if float((scores_arr >= t).mean()) <= max_contact_share])
        if len(candidates) == 0:
            raise ValueError(f"No candidate threshold satisfies max_contact_share={max_contact_share}")
    values = [expected_net_value(y_true, scores_arr, float(t), clv, contact_cost, success_rate) for t in candidates]
    return float(candidates[int(np.argmax(values))])


def customer_economics(
    frame: pd.DataFrame,
    base_churn_rate: float,
    params: EconomicsParams,
) -> pd.DataFrame:
    """Per-customer annual margin, CLV, retention contact cost, and break-even probability (Member 2 formulas)."""
    margin = kpi.annual_margin(frame["balance"], frame["products_number"], params)
    clv_eur = kpi.clv(margin, base_churn_rate, params)
    cost_eur = kpi.contact_cost_eur(margin, params)
    break_even = kpi.break_even_probability(clv_eur, cost_eur, params)
    return pd.DataFrame(
        {
            "annual_margin_eur": margin,
            "clv_eur": clv_eur,
            "contact_cost_eur": cost_eur,
            "break_even_prob": break_even,
        },
        index=frame.index,
    )


def business_threshold_curve(
    y_true: pd.Series,
    scores: pd.Series | np.ndarray,
    clv_eur: pd.Series,
    cost_eur: pd.Series,
    params: EconomicsParams,
    grid: np.ndarray | None = None,
    max_contact_share: float | None = None,
) -> pd.DataFrame:
    """Evaluate Member 2's kpi.threshold_curve (0.01 grid by default), with optional capacity cap."""
    score_series = pd.Series(scores, index=y_true.index) if not isinstance(scores, pd.Series) else scores
    curve = kpi.threshold_curve(y_true, score_series, clv_eur, cost_eur, params, grid=grid)
    if max_contact_share is not None:
        curve = curve[curve["flagged_share"] <= max_contact_share].reset_index(drop=True)
        if curve.empty:
            raise ValueError(f"No threshold on grid satisfies max_contact_share={max_contact_share}")
    return curve


def business_optimal_threshold(curve: pd.DataFrame) -> float:
    """Threshold with the highest net value on the validation curve (Member 2's kpi.optimal_threshold)."""
    return kpi.optimal_threshold(curve)


def personalized_outcome(
    y_true: pd.Series,
    scores: pd.Series | np.ndarray,
    clv_eur: pd.Series,
    cost_eur: pd.Series,
    break_even_prob: pd.Series,
    params: EconomicsParams,
) -> dict[str, float]:
    """Outcome of contacting customer i iff score_i >= break_even_i (per-customer economic rule)."""
    s = np.asarray(scores, dtype=float)
    be = break_even_prob.to_numpy(dtype=float)
    y = y_true.to_numpy().astype(bool)
    flagged = s >= be
    n_flagged = int(flagged.sum())
    true_pos = int((flagged & y).sum())
    saved = float(params.offer_success_rate * clv_eur.to_numpy()[flagged & y].sum())
    cost = float(cost_eur.to_numpy()[flagged].sum())
    return {
        "flagged": n_flagged,
        "flagged_share": n_flagged / len(y),
        "precision": true_pos / n_flagged if n_flagged else 0.0,
        "recall": true_pos / int(y.sum()) if y.any() else 0.0,
        "saved_clv_eur": saved,
        "cost_eur": cost,
        "net_value_eur": saved - cost,
        "roi": (saved - cost) / cost if cost else 0.0,
    }


def build_risk_bands(threshold: float, train_rate: float) -> dict[str, list[float]]:
    """Construct strictly ordered low / medium / high risk bands aligned with the action threshold.

    high   = [threshold, 1.0]         flagged for retention action (predicted_churn == True)
    medium = [medium_low, threshold]  watchlist / low-cost nudge
    low    = [0.0, medium_low]        standard communications only

    When threshold is well above the training churn base rate (e.g. max-F1 0.366 > 0.207),
    medium starts at the base rate. When the business threshold sits near or below the base
    rate (e.g. 0.20 <= 0.207), medium starts at half the threshold (0.10) so the band never
    collapses or inverts.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    medium_low = float(train_rate) if threshold >= train_rate + 0.05 else round(float(threshold) / 2.0, 4)
    assert 0.0 < medium_low < threshold < 1.0, (medium_low, threshold)
    return {
        "low": [0.0, medium_low],
        "medium": [medium_low, float(threshold)],
        "high": [float(threshold), 1.0],
    }
