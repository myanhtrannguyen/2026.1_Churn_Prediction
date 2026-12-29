"""Cross-check of this package's numbers against the figures Member 1 published.

Member 1's findings (docs/eda/eda_raw_insights.txt, docs/eda/eda_generated_insights.txt) are
typed as published values below. Each one is recomputed here from the data with our own code
paths; a row is a match when both agree to the precision M1 reported. Member 1's files are
read-only for us: nothing in them is changed.
"""

from __future__ import annotations

import pandas as pd

RAW_DOC = "docs/eda/eda_raw_insights.txt"
GEN_DOC = "docs/eda/eda_generated_insights.txt"


def _rate(df: pd.DataFrame, mask: pd.Series) -> float:
    return round(100 * df.loc[mask, "churn"].mean(), 2)


def reconcile(raw: pd.DataFrame, generated: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per M1 claim: source, claim, M1 value, our value, match flag."""
    tx = generated["transactions"]
    act = generated["customer_monthly_activity"]
    feat = generated["customer_features"]
    joined = feat.merge(raw[["customer_id", "churn"]], on="customer_id", validate="one_to_one")
    month_tx = (
        tx.assign(month=pd.to_datetime(tx["transaction_date"]).dt.to_period("M").dt.to_timestamp())
        .groupby(["customer_id", "month"])
        .size()
    )
    grid = act.assign(month=pd.to_datetime(act["month_start"])).merge(
        month_tx.rename("tx").reset_index(), on=["customer_id", "month"], how="left"
    )
    grid["tx"] = grid["tx"].fillna(0)
    active = grid.merge(raw[["customer_id", "active_member"]], on="customer_id")
    mix = tx["transaction_type"].value_counts(normalize=True) * 100
    nonzero_bal = raw["balance"] > 0
    tenure_rates = raw.groupby("tenure")["churn"].mean() * 100

    rows: list[tuple[str, str, float, float, int]] = [
        # (source, claim, M1 value, our value, decimals)
        (RAW_DOC, "Customers", 10_000, len(raw), 0),
        (RAW_DOC, "Churned customers", 2_037, int(raw["churn"].sum()), 0),
        (RAW_DOC, "Churn rate, %", 20.37, round(100 * raw["churn"].mean(), 2), 2),
    ]
    for k, v in {1: 27.71, 2: 7.58, 3: 82.71, 4: 100.0}.items():
        rows.append(
            (RAW_DOC, f"Churn %, {k} product(s)", v, _rate(raw, raw["products_number"] == k), 2)
        )
    for c, v in {"Germany": 32.44, "France": 16.15, "Spain": 16.67}.items():
        rows.append((RAW_DOC, f"Churn %, {c}", v, _rate(raw, raw["country"] == c), 2))
    rows += [
        (RAW_DOC, "Churn %, inactive members", 26.85, _rate(raw, raw["active_member"] == 0), 2),
        (RAW_DOC, "Churn %, active members", 14.27, _rate(raw, raw["active_member"] == 1), 2),
        (RAW_DOC, "Churn %, female", 25.07, _rate(raw, raw["gender"] == "Female"), 2),
        (RAW_DOC, "Churn %, male", 16.46, _rate(raw, raw["gender"] == "Male"), 2),
        (RAW_DOC, "Median age, churned", 45, raw.loc[raw["churn"] == 1, "age"].median(), 0),
        (RAW_DOC, "Median age, retained", 36, raw.loc[raw["churn"] == 0, "age"].median(), 0),
        (RAW_DOC, "Pearson r, age vs churn", 0.285, raw["age"].corr(raw["churn"]), 3),
        (
            RAW_DOC,
            "Pearson r, products vs churn",
            -0.048,
            raw["products_number"].corr(raw["churn"]),
            3,
        ),
        (RAW_DOC, "Churn %, balance > 0", 24.08, _rate(raw, nonzero_bal), 2),
        (RAW_DOC, "Churn %, zero balance", 13.82, _rate(raw, ~nonzero_bal), 2),
        (RAW_DOC, "Churn %, with credit card", 20.18, _rate(raw, raw["credit_card"] == 1), 2),
        (RAW_DOC, "Churn %, without credit card", 20.81, _rate(raw, raw["credit_card"] == 0), 2),
        (RAW_DOC, "Lowest churn % across tenure years", 17.22, round(tenure_rates.min(), 2), 2),
        (RAW_DOC, "Highest churn % across tenure years", 23.00, round(tenure_rates.max(), 2), 2),
        (GEN_DOC, "Transactions", 506_854, len(tx), 0),
        (GEN_DOC, "Customer-month activity rows", 60_000, len(act), 0),
        (GEN_DOC, "Customers with blank recency", 14, int(feat["recency_days"].isna().sum()), 0),
        (
            GEN_DOC,
            "Customers with no transaction in 90 days",
            65,
            int((feat["has_txn_90d"] == 0).sum()),
            0,
        ),
        (GEN_DOC, "Bill payments, % of transactions", 45.08, round(mix["bill_payment"], 2), 2),
        (GEN_DOC, "Outgoing transfers, % of transactions", 34.95, round(mix["transfer_out"], 2), 2),
        (
            GEN_DOC,
            "Cash withdrawals, % of transactions",
            19.97,
            round(mix["cash_withdrawal"], 2),
            2,
        ),
        (
            GEN_DOC,
            "ATM share of cash withdrawals, %",
            84.96,
            round(
                100
                * (tx.loc[tx["transaction_type"] == "cash_withdrawal", "channel"] == "ATM").mean(),
                2,
            ),
            2,
        ),
        (
            GEN_DOC,
            "Active: transactions per customer-month",
            9.56,
            round(active.loc[active["active_member"] == 1, "tx"].mean(), 2),
            2,
        ),
        (
            GEN_DOC,
            "Active: logins per customer-month",
            12.71,
            round(active.loc[active["active_member"] == 1, "app_login_count"].mean(), 2),
            2,
        ),
        (
            GEN_DOC,
            "Inactive: transactions per customer-month",
            7.26,
            round(active.loc[active["active_member"] == 0, "tx"].mean(), 2),
            2,
        ),
        (
            GEN_DOC,
            "Inactive: logins per customer-month",
            10.63,
            round(active.loc[active["active_member"] == 0, "app_login_count"].mean(), 2),
            2,
        ),
        (
            GEN_DOC,
            "Spearman, transactions vs logins (monthly)",
            0.710,
            grid["tx"].corr(grid["app_login_count"], method="spearman"),
            3,
        ),
        (
            GEN_DOC,
            "Customer-months with a complaint, %",
            3.10,
            round(100 * (act["complaint_count"] > 0).mean(), 2),
            2,
        ),
        (
            GEN_DOC,
            "Customer-months with no transactions, %",
            4.26,
            round(100 * (grid["tx"] == 0).mean(), 2),
            2,
        ),
        (
            GEN_DOC,
            "Median 90-day transactions, retained",
            20,
            joined.loc[joined["churn"] == 0, "frequency_90d"].median(),
            0,
        ),
        (
            GEN_DOC,
            "Median 90-day transactions, churned",
            19,
            joined.loc[joined["churn"] == 1, "frequency_90d"].median(),
            0,
        ),
    ]
    out = pd.DataFrame(
        rows, columns=["source", "claim", "member1_value", "member2_value", "decimals"]
    )
    out["match"] = [
        abs(a - b) < 0.5 * 10**-d + 1e-9
        for a, b, d in zip(out["member1_value"], out["member2_value"], out["decimals"], strict=True)
    ]
    return out.drop(columns="decimals")
