"""Rules for choosing the operating threshold on validation data.

max_f1_threshold      statistical placeholder: best F1 on validation.
cost_based_threshold  business rule: maximize expected net retention value on validation.

Cost model (per customer the bank contacts):
    value if a churner is contacted   = success_rate * clv - contact_cost
    value if a non-churner is contacted = -contact_cost
    value if nobody is contacted      = 0 (baseline)
So contacting a customer with churn probability p pays off when
    p * success_rate * clv > contact_cost   <=>   p > contact_cost / (success_rate * clv)
Picking the threshold on validation outcomes (instead of plugging into that formula) also
corrects for probabilities that are not perfectly calibrated.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def max_f1_threshold(y_true, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])


def expected_net_value(y_true, scores, threshold: float, clv: float, contact_cost: float,
                       success_rate: float) -> float:
    y = np.asarray(y_true)
    flagged = np.asarray(scores) >= threshold
    saved = success_rate * clv * (flagged & (y == 1)).sum()
    return float(saved - contact_cost * flagged.sum())


def cost_based_threshold(y_true, scores, clv: float, contact_cost: float, success_rate: float,
                         max_contact_share: float | None = None) -> float:
    """Threshold that maximizes expected net value on validation.

    max_contact_share optionally caps the share of customers staff can contact (capacity limit).
    """
    candidates = np.unique(np.asarray(scores))
    if max_contact_share is not None:
        cap = np.quantile(scores, 1 - max_contact_share)
        candidates = candidates[candidates >= cap]
    values = [expected_net_value(y_true, scores, t, clv, contact_cost, success_rate) for t in candidates]
    return float(candidates[int(np.argmax(values))])
