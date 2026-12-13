"""Statistics behind the EDA charts and findings (pure functions, no plotting).

Everything reported in reports/eda/eda_findings.md is computed here, never typed by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SMALL_GROUP = 300  # groups below this size get a warning in charts and tables


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (well behaved at 0%, 100% and small n)."""
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def churn_by_group(groups: pd.Series, churn: pd.Series) -> pd.DataFrame:
    """Churn rate per group with group size, Wilson CI, share of all churners and a small-n flag.

    Rows keep the group order (categorical order if `groups` is categorical).
    """
    frame = pd.DataFrame({"group": groups, "churn": churn})
    agg = frame.groupby("group", observed=True)["churn"].agg(n="size", churned="sum")
    agg["churn_rate"] = agg["churned"] / agg["n"]
    bounds = [wilson_interval(int(k), int(n)) for k, n in zip(agg.churned, agg.n, strict=True)]
    agg["ci_low"], agg["ci_high"] = zip(*bounds, strict=True)
    agg["share_of_all_churn"] = agg["churned"] / agg["churned"].sum()
    agg["small_group"] = agg["n"] < SMALL_GROUP
    return agg.reset_index()


def age_band(age: pd.Series) -> pd.Series:
    bins = [0, 29, 39, 49, 59, np.inf]
    labels = ["<30", "30-39", "40-49", "50-59", "60+"]
    return pd.cut(age, bins=bins, labels=labels)


def balance_band(balance: pd.Series) -> pd.Series:
    """Zero balance as its own group, then quartiles of the non-zero balances."""
    out = pd.Series("Zero", index=balance.index, dtype="object")
    positive = balance > 0
    quartiles = pd.qcut(balance[positive], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    out[positive] = quartiles.astype(str)
    return pd.Categorical(
        out, categories=["Zero", "Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], ordered=True
    )


def credit_band(score: pd.Series) -> pd.Series:
    bins = [0, 499, 599, 699, 799, np.inf]
    labels = ["<500", "500-599", "600-699", "700-799", "800+"]
    return pd.cut(score, bins=bins, labels=labels)


def quantile_band(values: pd.Series, q: int = 4, label: str = "Q") -> pd.Series:
    """Rank-based quantile bands; ties share a band, so band sizes can differ."""
    pct = values.rank(method="average", pct=True)
    band = np.ceil(pct * q).clip(1, q).astype("Int64")
    return band.map(lambda b: f"{label}{b}" if pd.notna(b) else "n/a")


def iqr_outliers(frame: pd.DataFrame, columns: list[str], k: float = 1.5) -> pd.DataFrame:
    """Tukey fence outlier counts per numeric column."""
    rows = []
    for col in columns:
        x = frame[col].dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        out = (x < low) | (x > high)
        rows.append(
            {
                "column": col,
                "n": len(x),
                "min": x.min(),
                "q1": q1,
                "median": x.median(),
                "q3": q3,
                "max": x.max(),
                "lower_fence": low,
                "upper_fence": high,
                "outliers": int(out.sum()),
                "outlier_share": out.mean(),
            }
        )
    return pd.DataFrame(rows)


def correlation_with_target(
    frame: pd.DataFrame, columns: list[str], target: str = "churn", method: str = "pearson"
) -> pd.DataFrame:
    """Correlation of each column with the target, sorted by absolute strength."""
    values = frame[columns].corrwith(frame[target], method=method)
    out = values.rename(method).to_frame()
    out["abs"] = out[method].abs()
    return out.sort_values("abs", ascending=False).drop(columns="abs")


def rfm_scores(features: pd.DataFrame) -> pd.DataFrame:
    """RFM scores 1-5 (5 = best) from rank percentiles, plus a named segment.

    Recency: fewer days is better; customers with no transaction in six months get R = 1.
    Frequency / Monetary: 90-day transaction count and EUR amount. Ties share a score,
    so quintile sizes are unequal (recency is heavily tied at 1-3 days).
    """

    def score(values: pd.Series) -> pd.Series:
        return np.ceil(values.rank(method="average", pct=True) * 5).clip(1, 5).astype(int)

    out = pd.DataFrame({"customer_id": features["customer_id"]}, index=features.index)
    recency = features["recency_days"]
    out["R"] = (6 - score(recency.dropna())).reindex(features.index).fillna(1).astype(int)
    out["F"] = score(features["frequency_90d"])
    out["M"] = score(features["monetary_90d_cents"])
    out["segment"] = [rfm_segment(r, f) for r, f in zip(out["R"], out["F"], strict=True)]
    return out


def rfm_segment(r: int, f: int) -> str:
    if r >= 4 and f >= 4:
        return "Champions"
    if f >= 4:
        return "Loyal"
    if r >= 4:
        return "Recent, low frequency"
    if r <= 2 and f <= 2:
        return "Hibernating"
    if r <= 2:
        return "At risk"
    return "Needs attention"


def trend_band(delta: pd.Series, tolerance: int = 5) -> pd.Series:
    """Declining / stable / growing from the 3-month vs previous-3-month difference."""
    return pd.Series(
        np.select([delta < -tolerance, delta > tolerance], ["Declining", "Growing"], "Stable"),
        index=delta.index,
    )


# ---------------------------------------------------------------- interactions and tests
def churn_crosstab(
    rows: pd.Series, cols: pd.Series, churn: pd.Series, min_n: int = 50
) -> dict[str, pd.DataFrame]:
    """Churn rate, group size and churner count for every (row, column) cell.

    Cells with fewer than `min_n` customers have their rate set to NaN: such rates are noise.
    """
    frame = pd.DataFrame({"r": rows, "c": cols, "churn": churn})
    grouped = frame.groupby(["r", "c"], observed=True)["churn"]
    n = grouped.size().unstack()
    churned = grouped.sum().unstack()
    rate = (churned / n).where(n >= min_n)
    return {"rate": rate, "n": n.fillna(0).astype(int), "churned": churned.fillna(0).astype(int)}


def cramers_v(chi2: float, n: int, shape: tuple[int, int]) -> float:
    """Cramér's V effect size in [0, 1] (0 = independent)."""
    k = min(shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 and n > 0 else float("nan")


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted.tolist()


def chi_square_tests(groups: dict[str, pd.Series], churn: pd.Series, source: dict[str, str]):
    """Chi-square test of independence between each grouping and churn.

    No continuity correction (so 2x2 tables use the same statistic as larger ones). Reports
    the effect size (Cramér's V), the smallest expected cell count (the test is unreliable when
    it is below 5), and Holm-adjusted p-values across all tests.
    """
    from scipy.stats import chi2_contingency

    rows = []
    for name, values in groups.items():
        table = pd.crosstab(values, churn)
        chi2, p, dof, expected = chi2_contingency(table, correction=False)
        rows.append(
            {
                "dimension": name,
                "source": source[name],
                "levels": table.shape[0],
                "n": int(table.to_numpy().sum()),
                "chi2": float(chi2),
                "dof": int(dof),
                "p_value": float(p),
                "cramers_v": cramers_v(chi2, int(table.to_numpy().sum()), table.shape),
                "min_expected": float(expected.min()),
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_value"].tolist())
    out["significant"] = out["p_holm"] < 0.05
    return out.sort_values("cramers_v", ascending=False).reset_index(drop=True)
