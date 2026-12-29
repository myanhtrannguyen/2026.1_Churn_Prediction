"""Compare the delivered synthetic tables with the values the generator was configured to produce.

Usage (from the repository root):
    python src/data_preprocess/check_realism.py
Writes reports/realism/configured_vs_simulated.csv.
The interpretation is in docs/synthetic_data_realism.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "data" / "generate"
OUT_DIR = ROOT / "reports" / "realism"


def interval(share: float, n: int) -> tuple[float, float]:
    """95% range expected for a share when `n` independent draws use the configured probability."""
    half = 1.96 * math.sqrt(share * (1 - share) / n)
    return share - half, share + half


def share_row(name: str, configured: float, hits: pd.Series) -> dict[str, object]:
    low, high = interval(configured, len(hits))
    value = float(hits.mean())
    return {
        "measure": name,
        "configured": configured,
        "simulated": value,
        "expected_low": low,
        "expected_high": high,
        "within_expected": low <= value <= high,
        "n": len(hits),
    }


def median_row(name: str, median_eur: float, log_sd: float, cents: pd.Series) -> dict[str, object]:
    """The log of the sample median has standard error 1.2533 * sd / sqrt(n)."""
    half = 1.96 * 1.2533 * log_sd / math.sqrt(len(cents))
    low, high = median_eur * math.exp(-half), median_eur * math.exp(half)
    value = float(cents.median()) / 100
    return {
        "measure": name,
        "configured": median_eur,
        "simulated": value,
        "expected_low": low,
        "expected_high": high,
        "within_expected": low <= value <= high,
        "n": len(cents),
    }


def configured_vs_simulated(
    transactions: pd.DataFrame, batches: pd.DataFrame, config: dict
) -> pd.DataFrame:
    rows = []
    kinds = config["transaction_types"]
    for kind, weight in zip(kinds, config["transaction_weights"], strict=True):
        rows.append(share_row(f"{kind}: share of transactions", weight, transactions.transaction_type == kind))
    for kind, median in zip(kinds, config["median_amounts_eur"], strict=True):
        cents = transactions.loc[transactions.transaction_type == kind, "amount_eur_cents"]
        rows.append(median_row(f"{kind}: median amount (EUR)", median, config["amount_log_sd"], cents))
    cash = transactions[transactions.transaction_type == "cash_withdrawal"]
    rows.append(share_row("cash_withdrawal: ATM share", config["atm_probability"], cash.channel == "ATM"))

    logins = batches.pivot(index="customer_id", columns="batch_id", values="logins_last_month")
    kept = config["login_retention"]
    before, after = int(logins["stable"].sum()), int(logins["login_drift"].sum())
    low, high = interval(kept, before)
    rows.append(
        {
            "measure": "login drift batch: July logins kept",
            "configured": kept,
            "simulated": after / before,
            "expected_low": low,
            "expected_high": high,
            "within_expected": low <= after / before <= high,
            "n": before,
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    config = json.loads((GENERATED / "run_metadata.json").read_text(encoding="utf-8"))["config"]
    transactions = pd.read_csv(GENERATED / "transactions.csv")
    batches = pd.read_csv(GENERATED / "monitoring_batches.csv")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks = configured_vs_simulated(transactions, batches, config)
    checks.round(4).to_csv(OUT_DIR / "configured_vs_simulated.csv", index=False)
    print(checks.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
