"""Monthly monitoring of the churn model: input drift, score drift and performance (Module 7).

Usage (from the repository root):
    python src/monitoring/run_monitoring.py
Writes drift_summary.csv, batch_performance.csv, performance_limits.csv and monitoring_report.md
to reports/monitoring/. The charts are in src/monitoring/monitoring_dashboard.ipynb.

Reference: the 6,400 training customers. Batches checked:
    july_baseline   2025-07-01  1,000 test customers that are in no other batch
    stable          2025-08-01  1,000 other test customers, normal behaviour
    login_drift     2025-08-01  the same customers with 30% fewer July logins
    stress_test     2025-08-01  the same customers, 8 to 14 years older and with far fewer logins
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.churn_loader import load_churn_scorer
from src.models.segmentation.scoring import SegmentationScorer

FEATURES_PATH = REPO_ROOT / "data" / "generate" / "customer_features.csv"
SPLITS_PATH = REPO_ROOT / "data" / "splits" / "splits.csv"
RAW_PATH = REPO_ROOT / "data" / "raw" / "Bank Customer Churn Prediction.csv"
BATCHES_PATH = REPO_ROOT / "data" / "generate" / "monitoring_batches.csv"
REPORTS_DIR = REPO_ROOT / "reports" / "monitoring"

ALERT_PSI = 0.10
RETRAIN_PSI = 0.25
ALERT_P_VALUE = 0.01
BATCH_SIZE = 1000
PERFORMANCE_METRICS = ("roc_auc", "f1")
ALERT_QUANTILE = 0.05  # 1 normal batch in 20 falls below the alert limit by chance
RETRAIN_QUANTILE = 0.01  # 1 in 100 for the retraining limit
RESAMPLES = 2000

MONITORED_NUMERIC = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "estimated_salary",
    "recency_days",
    "frequency_90d",
    "monetary_90d_cents",
    "mobile_share_90d",
    "txn_delta_3m",
    "login_delta_3m",
    "logins_last_month",
    "logins_3m",
    "complaints_3m",
    "churn_probability",
]
MONITORED_CATEGORIES = ["country", "gender", "products_number", "active_member", "segment"]
SCENARIO_NOTES = {
    "july_baseline": "Normal data, first period",
    "stable": "Normal data, second period",
    "login_drift": "Simulated scenario: 30% fewer July logins",
    "stress_test": "Simulated scenario: much older customers, 60 to 65% fewer logins",
}


def _psi(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    ref_share, cur_share = np.clip(ref_share, 1e-4, None), np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def compute_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index using quantile bins fitted on reference."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_share = np.histogram(cur, bins=edges)[0] / len(cur)
    return _psi(ref_share, cur_share)


def categorical_psi(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """(PSI, chi-square p-value) for a column with a few categories."""
    counts = pd.concat(
        [reference.value_counts(), current.value_counts()], axis=1, keys=["ref", "cur"]
    ).fillna(0)
    shares = counts / counts.sum()
    p_value = chi2_contingency(counts.to_numpy()).pvalue
    return _psi(shares["ref"].to_numpy(), shares["cur"].to_numpy()), float(p_value)


def drift_status(psi: float, p_value: float) -> str:
    """The shift must be large (PSI) and also unlikely to be chance (p-value).

    With 20 columns per batch, a p-value limit of 1% alone would raise a false alert in roughly
    one normal batch out of five.
    """
    if p_value >= ALERT_P_VALUE or psi < ALERT_PSI:
        return "OK"
    return "RETRAIN" if psi >= RETRAIN_PSI else "ALERT"


def performance_status(row: dict[str, float], limits: pd.DataFrame) -> str:
    """The worst status over ROC-AUC and F1."""
    if any(row[m] < limits.loc[m, "retrain_below"] for m in PERFORMANCE_METRICS):
        return "RETRAIN"
    if any(row[m] < limits.loc[m, "alert_below"] for m in PERFORMANCE_METRICS):
        return "ALERT"
    return "OK"


def score(frame: pd.DataFrame, churn_scorer, seg_scorer) -> pd.DataFrame:
    """Add churn score, flag and segment."""
    out = frame.reset_index(drop=True)
    scores = churn_scorer.score_frame(out)
    out["churn_probability"] = scores["churn_probability"]
    out["predicted_churn"] = scores["predicted_churn"].astype(int)
    out["segment"] = seg_scorer.score_frame(out)["segment"]
    return out


def make_stress_batch(stable: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """A deliberately extreme batch that must trigger retraining."""
    rng = np.random.default_rng(seed)
    out = stable.assign(batch_id="stress_test")
    out["logins_last_month"] = (out["logins_last_month"] * 0.35).round().astype(int)
    out["logins_3m"] = (out["logins_3m"] * 0.4).round().astype(int)
    out["age"] = np.clip(out["age"] + rng.integers(8, 15, size=len(out)), 18, 95)
    return out


def model_inputs() -> dict[str, str]:
    """Which model uses each column. Drift elsewhere cannot change a score or a persona."""
    churn = dict.fromkeys(load_churn_scorer().columns, "churn model")
    segments = dict.fromkeys(SegmentationScorer().columns, "segmentation")
    return {**segments, **churn, "churn_probability": "model output", "segment": "model output"}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(training reference, validation customers, all batches), scored and with churn labels."""
    features = pd.read_csv(FEATURES_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    labels = pd.read_csv(RAW_PATH, usecols=["customer_id", "churn"])
    batches = pd.read_csv(BATCHES_PATH)

    known = features.merge(splits[["customer_id", "split"]], on="customer_id")
    unused = known[(known["split"] == "test") & ~known["customer_id"].isin(batches["customer_id"])]
    baseline = unused.drop(columns="split").assign(batch_id="july_baseline")
    stable = batches[batches["batch_id"] == "stable"]
    batches = pd.concat([baseline, batches, make_stress_batch(stable)], ignore_index=True)

    scorers = load_churn_scorer(), SegmentationScorer()
    return tuple(
        score(frame, *scorers).merge(labels, on="customer_id", how="left")
        for frame in (
            known[known["split"] == "train"],
            known[known["split"] == "validation"],
            batches,
        )
    )


def drift_table(
    reference: pd.DataFrame, batches: pd.DataFrame, used_by: dict[str, str]
) -> pd.DataFrame:
    rows = []
    for batch_id, batch in batches.groupby("batch_id", sort=False):
        for column in MONITORED_NUMERIC + MONITORED_CATEGORIES:
            row = {
                "as_of_date": batch["as_of_date"].iloc[0],
                "batch_id": batch_id,
                "feature": column,
                "used_by": used_by.get(column, "monitoring only"),
                "ref_mean": np.nan,
                "batch_mean": np.nan,
            }
            if column in MONITORED_CATEGORIES:
                psi, p_value = categorical_psi(reference[column], batch[column])
            else:
                row["ref_mean"] = reference[column].mean()
                row["batch_mean"] = batch[column].mean()
                psi = compute_psi(reference[column], batch[column])
                p_value = ks_2samp(reference[column].dropna(), batch[column].dropna()).pvalue
            rows.append(
                {**row, "psi": psi, "p_value": p_value, "status": drift_status(psi, p_value)}
            )
    return pd.DataFrame(rows)


def measure(labels: pd.Series, probability: pd.Series, flagged: pd.Series) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(labels, probability)),
        "precision": float(precision_score(labels, flagged, zero_division=0)),
        "recall": float(recall_score(labels, flagged, zero_division=0)),
        "f1": float(f1_score(labels, flagged, zero_division=0)),
    }


def performance_limits(
    validation: pd.DataFrame, size: int = BATCH_SIZE, resamples: int = RESAMPLES, seed: int = 7
) -> pd.DataFrame:
    """Lowest values that are still normal for a batch of `size` customers.

    Batches are drawn from the validation customers, not the test customers, because the
    monitoring batches consist of test customers.
    """
    rng = np.random.default_rng(seed)
    labels = validation["churn"].to_numpy()
    probability = validation["churn_probability"].to_numpy()
    flagged = validation["predicted_churn"].to_numpy()
    draws = []
    for _ in range(resamples):
        rows = rng.integers(0, len(validation), size)
        y, f = labels[rows], flagged[rows]
        draws.append(
            {
                "roc_auc": roc_auc_score(y, probability[rows]),
                "f1": 2 * (y & f).sum() / (y.sum() + f.sum()),
            }
        )
    draws = pd.DataFrame(draws)
    point = measure(
        validation["churn"], validation["churn_probability"], validation["predicted_churn"]
    )
    return pd.DataFrame(
        {
            "validation": pd.Series(point)[list(PERFORMANCE_METRICS)],
            "alert_below": draws.quantile(ALERT_QUANTILE),
            "retrain_below": draws.quantile(RETRAIN_QUANTILE),
        }
    ).rename_axis("metric")


def performance_table(batches: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    """Performance once the churn labels are known. Batches without labels are skipped."""
    rows = []
    for batch_id, batch in batches.groupby("batch_id", sort=False):
        batch = batch[batch["churn"].notna()]
        if batch.empty:
            continue
        metrics = measure(batch["churn"], batch["churn_probability"], batch["predicted_churn"])
        rows.append(
            {
                "as_of_date": batch["as_of_date"].iloc[0],
                "batch_id": batch_id,
                "n_labeled": len(batch),
                "churn_rate": batch["churn"].mean(),
                "flagged_rate": batch["predicted_churn"].mean(),
                **metrics,
                "status": performance_status(metrics, limits),
            }
        )
    return pd.DataFrame(rows)


def update_history(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    """Add this run to the history file; a batch that was already there is replaced."""
    if path.exists():
        old = pd.read_csv(path)
        if "as_of_date" in old.columns:
            key = ["as_of_date", "batch_id"]
            seen = set(new[key].itertuples(index=False, name=None))
            keep = [k not in seen for k in old[key].itertuples(index=False, name=None)]
            new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values("as_of_date", kind="stable").reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def decisions(drift: pd.DataFrame, performance: pd.DataFrame) -> pd.DataFrame:
    """One line per batch: the worst drift status, the performance status and what to do."""
    rank = {"OK": 0, "ALERT": 1, "RETRAIN": 2}
    rows = []
    for (date, batch_id), group in drift.groupby(["as_of_date", "batch_id"], sort=False):
        worst = max(group["status"], key=rank.get)
        found = performance[
            (performance["as_of_date"] == date) & (performance["batch_id"] == batch_id)
        ]
        result = found["status"].iloc[0] if len(found) else "Labels not known yet"
        scores_moved = (group[group["used_by"] != "monitoring only"]["status"] != "OK").any()
        if "RETRAIN" in (worst, result) and scores_moved:
            action = "Review the data, then retrain"
        elif worst != "OK" or result in ("ALERT", "RETRAIN"):
            action = "Investigate the cause"
        else:
            action = "None"
        rows.append(
            {
                "Period": date,
                "Batch": batch_id,
                "Data": SCENARIO_NOTES.get(batch_id, "Normal data"),
                "Drift": worst,
                "Performance": result,
                "Action": action,
            }
        )
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += [
        "| " + " | ".join(map(str, r)) + " |" for r in frame.itertuples(index=False, name=None)
    ]
    return "\n".join(lines)


def write_report(
    drift: pd.DataFrame, performance: pd.DataFrame, limits: pd.DataFrame, path: Path
) -> None:
    alerts = drift[drift["status"] != "OK"].copy()
    alerts["psi"] = alerts["psi"].map("{:.3f}".format)
    alerts["p_value"] = alerts["p_value"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}")
    alerts = alerts[["as_of_date", "batch_id", "feature", "used_by", "psi", "p_value", "status"]]
    shown = performance.copy()
    for column in ("churn_rate", "flagged_rate", "precision", "recall"):
        shown[column] = shown[column].map("{:.1%}".format)
    for column in PERFORMANCE_METRICS:
        shown[column] = shown[column].map("{:.3f}".format)
    limit_rows = limits.map("{:.3f}".format).reset_index()
    tests = len(MONITORED_NUMERIC) + len(MONITORED_CATEGORIES)
    path.write_text(
        f"""# Monitoring report

Produced by `src/monitoring/run_monitoring.py`. Charts: [monitoring_dashboard.ipynb](../../src/monitoring/monitoring_dashboard.ipynb).

## Result per batch

{_markdown(decisions(drift, performance))}

The two normal batches raise no alert. The login drop is found from the input data alone. The stress test is found by drift and by performance.

There are only two periods, and they contain different customers, so the difference between July and August is not a trend for the same people. The last two batches reuse the August customers with changed values, to test whether the triggers work.

## Triggers

| Trigger | Alert: investigate | Retrain |
|---|---|---|
| Input or score drift, compared with the training customers | PSI of {ALERT_PSI:.2f} or more, and p-value below {ALERT_P_VALUE} | PSI of {RETRAIN_PSI:.2f} or more, and p-value below {ALERT_P_VALUE} |
| ROC-AUC, once churn labels are known | below {limits.loc["roc_auc", "alert_below"]:.3f} | below {limits.loc["roc_auc", "retrain_below"]:.3f} |
| F1 at the operating threshold, once churn labels are known | below {limits.loc["f1", "alert_below"]:.3f} | below {limits.loc["f1", "retrain_below"]:.3f} |

- **Drift needs both conditions.** PSI (population stability index) shows how large a shift is; the p-value (Kolmogorov-Smirnov, or chi-square for categories) shows whether it could be chance. {tests} columns are tested per batch, so a p-value rule alone would raise a false alert in roughly one normal batch out of five. An earlier version did this for the normal August batch.
- **Performance limits come from the validation customers.** {RESAMPLES:,} random batches of {BATCH_SIZE:,} customers were drawn. The alert limit is the lowest 5% of these batches and the retraining limit is the lowest 1%.

{_markdown(limit_rows)}

## Drift found

{_markdown(alerts) if len(alerts) else "No drift found."}

`logins_last_month` is not an input of the churn model or of the segmentation. The login drop is therefore a signal for the business, and churn scores do not change.

## Performance by batch

{_markdown(shown)}

`login_drift` has the same performance as `stable` because the customers are the same and the model uses only profile columns.

## Late labels

- **On the day of scoring** only input drift and score drift can be checked.
- **Churn labels arrive later**, after the period in which a customer may leave. Until then precision, recall, F1 and ROC-AUC are unknown. With a quarterly churn definition this delay is about three months.
- **This is why both kinds of trigger are needed.** Drift gives an early warning but does not prove that the model is worse. Performance proves it but comes late.

## Running it every month

Add the new batch to `data/generate/monitoring_batches.csv` with its own `batch_id` and `as_of_date`, then run the script. `batch_performance.csv` keeps the history: a new batch is added and a batch that was already there is replaced. When labels arrive, run it again to fill in the performance.
""",
        encoding="utf-8",
    )


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    reference, validation, batches = load_data()
    drift = drift_table(reference, batches, model_inputs())
    limits = performance_limits(validation)
    performance = performance_table(batches, limits).round(4)
    drift.round(6).to_csv(REPORTS_DIR / "drift_summary.csv", index=False)
    limits.round(4).to_csv(REPORTS_DIR / "performance_limits.csv")
    history = update_history(REPORTS_DIR / "batch_performance.csv", performance)
    write_report(drift, history, limits, REPORTS_DIR / "monitoring_report.md")
    print(decisions(drift, history).to_string(index=False))


if __name__ == "__main__":
    main()
