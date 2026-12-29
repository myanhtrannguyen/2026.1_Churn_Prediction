"""Customer lookup, request building, value context and action rules for the Streamlit tool.

Pure functions (no Streamlit import) so they can be unit tested.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from analytics import kpi
from analytics.config import REPO_ROOT
from analytics.data_loading import find_generated_dir
from analytics.eda_stats import age_band
from app.api_client import Prediction

MODEL_METADATA = REPO_ROOT / "models" / "classification" / "churn_model_metadata.json"

# Columns sent to the API. The churn label is never sent and never shown to staff.
RECORD_COLUMNS = (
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


class CustomerNotFound(LookupError):
    pass


def load_customers(run_dir: Path | None = None) -> pd.DataFrame:
    """Customer feature table (profile and simulated behaviour), indexed by customer_id."""
    run = Path(run_dir) if run_dir else find_generated_dir()
    frame = pd.read_csv(run / "customer_features.csv")
    return frame.set_index("customer_id", drop=False)


def overall_churn_rate() -> float:
    """Churn rate used in the CLV estimate: the training rate, as in the model's own reports."""
    metadata = json.loads(MODEL_METADATA.read_text(encoding="utf-8"))
    return metadata["threshold_rule"]["clv_churn_rate"]


def parse_customer_id(text: str) -> int:
    cleaned = text.strip().replace(",", "")
    if not cleaned.isdigit() or int(cleaned) <= 0:
        raise ValueError("Enter a customer ID made of digits, for example 15634602.")
    return int(cleaned)


def find_customer(customers: pd.DataFrame, customer_id: int) -> pd.Series:
    if customer_id not in customers.index:
        raise CustomerNotFound(f"No customer with ID {customer_id} in the loaded data.")
    return customers.loc[customer_id]


def build_record(row: pd.Series) -> dict:
    """JSON-safe API request record: native Python types, blanks (NaN) as None."""
    record = {}
    for column in RECORD_COLUMNS:
        value = row[column]
        if isinstance(value, float) and math.isnan(value):
            value = None
        elif hasattr(value, "item"):
            value = value.item()
        record[column] = value
    return record


@dataclass(frozen=True)
class ValueContext:
    """Estimated economics for one customer (assumptions, not observed values)."""

    clv_eur: float
    contact_cost_eur: float
    break_even_probability: float
    worth_contacting: bool


def value_context(
    row: pd.Series, probability: float, churn: float, case: str = "base"
) -> ValueContext:
    p = kpi.EconomicsParams.from_case(case)
    balance, products = pd.Series([row["balance"]]), pd.Series([row["products_number"]])
    margin = kpi.annual_margin(balance, products, p)
    clv = float(kpi.clv(margin, churn, p).iloc[0])
    cost = float(kpi.contact_cost_eur(margin, p).iloc[0])
    break_even = float(kpi.break_even_probability(clv, cost, p))
    return ValueContext(clv, cost, break_even, probability >= break_even)


GENERIC_ACTIONS = {
    "high": "Call within 48 hours with a personalised retention offer (fee waiver or rate bonus).",
    "medium": "Send an in-app or e-mail nudge and review product fit at the next contact.",
    "low": "No retention action. Keep the customer in standard communications.",
}
LOW_VALUE_HIGH_RISK = (
    "Send an automated message instead of calling. The churn risk is high, but a personal offer "
    "is expected to cost more than it saves for this customer."
)


def choose_action(prediction: Prediction, value: ValueContext) -> tuple[str, str]:
    """(action text, source).

    The API chooses the action from persona and risk band. It does not know the business
    assumptions, so the app replaces a costly high-risk action when it is not worth its cost.
    """
    if prediction.risk_band == "high" and not value.worth_contacting:
        return LOW_VALUE_HIGH_RISK, "Cost check on estimated customer value"
    if prediction.suggested_action:
        return prediction.suggested_action, "Retention policy for this segment and risk level"
    return GENERIC_ACTIONS[prediction.risk_band], "General rule for this risk level"


def _days_ago(days: int) -> str:
    return "1 day ago" if days == 1 else f"{days} days ago"


def behaviour_summary(row: pd.Series) -> dict[str, str]:
    """Plain-language summary of the simulated behaviour features."""
    recency = row["recency_days"]
    return {
        "Last transaction": "none in 6 months" if pd.isna(recency) else _days_ago(int(recency)),
        "Transactions, last 90 days": f"{int(row['frequency_90d'])}",
        "Spend, last 90 days": f"EUR {row['monetary_90d_cents'] / 100:,.0f}",
        "App logins, last 3 months": f"{int(row['logins_3m'])}",
        "Transaction trend": f"{int(row['txn_delta_3m']):+d} vs previous 3 months",
        "Complaints, last 3 months": f"{int(row['complaints_3m'])}",
        "Main channel": max(
            (
                ("mobile", row["mobile_share_90d"]),
                ("branch", row["branch_share_90d"]),
                ("ATM", row["atm_share_90d"]),
            ),
            key=lambda kv: kv[1],
        )[0],
    }


COMPARE_FIELDS = (
    ("Age", "age", "{:.0f} years"),
    ("Balance", "balance", "EUR {:,.0f}"),
    ("Tenure", "tenure", "{:.0f} years"),
    ("Transactions, 90 days", "frequency_90d", "{:.0f}"),
    ("App logins, 3 months", "logins_3m", "{:.0f}"),
)


def percentile(series: pd.Series, value: float) -> float:
    """Share of customers (0-100) with a value at or below `value`."""
    return float((series <= value).mean() * 100)


def comparisons(row: pd.Series, customers: pd.DataFrame) -> list[dict]:
    """Where this customer sits among all customers, per field (percentile rank)."""
    return [
        {
            "label": label,
            "value": fmt.format(row[column]),
            "percentile": percentile(customers[column], row[column]),
        }
        for label, column, fmt in COMPARE_FIELDS
    ]


def peer_churn(row: pd.Series, raw: pd.DataFrame, min_n: int = 150) -> dict:
    """Observed churn rate of customers like this one (age band, product count, country).

    Widens the definition (drops country, then product count) until the group has `min_n`
    customers, so the rate is not dominated by a handful of people.
    """
    bands = age_band(raw["age"])
    mine = age_band(pd.Series([row["age"]])).iloc[0]
    levels = (
        (
            "same age band, product count and country",
            (bands == mine)
            & (raw["products_number"] == row["products_number"])
            & (raw["country"] == row["country"]),
        ),
        (
            "same age band and product count",
            (bands == mine) & (raw["products_number"] == row["products_number"]),
        ),
        ("same age band", bands == mine),
    )
    for description, mask in levels:
        if mask.sum() >= min_n or description == levels[-1][0]:
            return {
                "rate": float(raw.loc[mask, "churn"].mean()),
                "n": int(mask.sum()),
                "description": description,
                "age_band": str(mine),
            }
