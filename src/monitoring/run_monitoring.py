"""Batch drift monitoring, alert/retrain triggers, and performance tracking (Module 7)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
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
ALERT_KS_P = 0.01

MONITORED_NUMERIC = [
    "credit_score", "age", "tenure", "balance", "estimated_salary",
    "recency_days", "frequency_90d", "monetary_90d_cents",
    "mobile_share_90d", "txn_delta_3m", "login_delta_3m",
    "logins_last_month", "logins_3m", "complaints_3m",
]


def compute_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index using quantile bins fitted on reference."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_pct = np.clip(np.histogram(ref, bins=edges)[0] / len(ref), 1e-4, None)
    cur_pct = np.clip(np.histogram(cur, bins=edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def trigger_status(psi: float, ks_p: float) -> str:
    if psi >= RETRAIN_PSI:
        return "RETRAIN_TRIGGER"
    if psi >= ALERT_PSI or ks_p < ALERT_KS_P:
        return "ALERT"
    return "OK"


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(FEATURES_PATH).set_index("customer_id")
    splits = pd.read_csv(SPLITS_PATH).set_index("customer_id")
    labels = pd.read_csv(RAW_PATH, usecols=["customer_id", "churn"]).set_index("customer_id")["churn"]
    batches = pd.read_csv(BATCHES_PATH)

    ref_df = features.loc[splits["split"] == "train"].reset_index()

    churn_scorer = load_churn_scorer()
    seg_scorer = SegmentationScorer()

    ref_scores = churn_scorer.score_frame(ref_df)
    ref_seg = seg_scorer.score_frame(ref_df)
    ref_df["churn_probability"] = ref_scores["churn_probability"].to_numpy()
    ref_df["segment"] = ref_seg["segment"].to_numpy()

    # Build an independent synthetic severe-drift test batch to validate retrain trigger
    rng = np.random.default_rng(2026)
    severe_batch = batches.loc[batches["batch_id"] == "stable"].copy()
    severe_batch["batch_id"] = "synthetic_severe_drift_test"
    severe_batch["logins_last_month"] = np.maximum(0, (severe_batch["logins_last_month"] * 0.35).round().astype(int))
    severe_batch["logins_3m"] = np.maximum(0, (severe_batch["logins_3m"] * 0.4).round().astype(int))
    severe_batch["age"] = np.clip(severe_batch["age"] + rng.integers(8, 15, size=len(severe_batch)), 18, 95)

    all_batches = pd.concat([batches, severe_batch], ignore_index=True)

    drift_rows = []
    perf_rows = []

    for batch_id, bdf in all_batches.groupby("batch_id", sort=False):
        bdf = bdf.reset_index(drop=True)
        b_scores = churn_scorer.score_frame(bdf)
        b_seg = seg_scorer.score_frame(bdf)
        bdf["churn_probability"] = b_scores["churn_probability"].to_numpy()
        bdf["predicted_churn"] = b_scores["predicted_churn"].to_numpy()
        bdf["segment"] = b_seg["segment"].to_numpy()

        # Input + Score drift
        for col in MONITORED_NUMERIC + ["churn_probability"]:
            psi = compute_psi(ref_df[col], bdf[col])
            ks_stat, ks_p = ks_2samp(
                pd.to_numeric(ref_df[col], errors="coerce").dropna(),
                pd.to_numeric(bdf[col], errors="coerce").dropna(),
            )
            drift_rows.append({
                "batch_id": batch_id,
                "feature": col,
                "ref_mean": round(float(ref_df[col].mean()), 4),
                "batch_mean": round(float(bdf[col].mean()), 4),
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 6),
                "status": trigger_status(psi, float(ks_p)),
            })

        # Performance when delayed labels arrive
        y_true = bdf["customer_id"].map(labels)
        valid_mask = y_true.notna()
        if valid_mask.any():
            yt = y_true[valid_mask].astype(int)
            yp_prob = bdf.loc[valid_mask, "churn_probability"]
            yp_pred = bdf.loc[valid_mask, "predicted_churn"].astype(int)
            perf_rows.append({
                "batch_id": batch_id,
                "n_labeled": int(valid_mask.sum()),
                "churn_rate": round(float(yt.mean()), 4),
                "flagged_rate": round(float(yp_pred.mean()), 4),
                "roc_auc": round(float(roc_auc_score(yt, yp_prob)), 4),
                "precision": round(float(precision_score(yt, yp_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yp_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yp_pred, zero_division=0)), 4),
            })

    drift_df = pd.DataFrame(drift_rows)
    perf_df = pd.DataFrame(perf_rows)
    drift_df.to_csv(REPORTS_DIR / "drift_summary.csv", index=False)
    perf_df.to_csv(REPORTS_DIR / "batch_performance.csv", index=False)

    flagged_drift = drift_df.loc[drift_df["status"] != "OK"]

    report_lines = [
        "# Model & Data Drift Monitoring Report (Module 7)",
        "",
        "## 1. Monitoring Setup & Triggers",
        f"- **Reference baseline:** `train` split (`n = {len(ref_df):,}`)",
        "- **Evaluated batches:** `stable` (`n = 1,000`), `login_drift` (`n = 1,000`), and `synthetic_severe_drift_test` (independent stress-test batch).",
        f"- **Alert Trigger:** `PSI >= {ALERT_PSI}` or `KS p-value < {ALERT_KS_P}`",
        f"- **Retraining Trigger:** `PSI >= {RETRAIN_PSI}` on any core predictor or score distribution.",
        "",
        "## 2. Triggered Drift Alerts & Retraining Signals",
        "",
        _df_to_markdown(flagged_drift) if not flagged_drift.empty else "_No drift alerts triggered._",
        "",
        "## 3. Batch Performance Tracking (When Matching Outcomes Arrive)",
        "",
        _df_to_markdown(perf_df),
        "",
        "## 4. Impact of Delayed Labels on Performance Monitoring",
        "- **Immediate observability (Day 0):** Input drift (`logins_last_month`, `logins_3m`, `login_delta_3m`) and prediction score drift (`churn_probability`) are observable immediately when a new batch is scored.",
        "- **Delayed outcome observability (30–90 days):** True churn labels arrive only after the observation window closes. During this blind spot, `precision`, `recall`, `F1`, and `ROC-AUC` cannot be computed for recent customers.",
        "- **Operational implication:** If the bank waited for delayed labels before reacting, a sudden login drop (`login_drift` batch) or demographic shift (`synthetic_severe_drift_test`) would go undetected for months. Combining immediate input/score PSI alerts with periodic outcome evaluation closes this gap.",
        "- **Note on current profile-only classifier:** Because `churn-xgb-profile-v1` uses profile features only, `login_drift` triggers input-feature alerts on login activity without shifting `churn_probability`; when behavioral features are included in future model versions, input drift will directly propagate to score drift.",
    ]
    (REPORTS_DIR / "monitoring_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print("Monitoring complete!")
    print("Triggered alerts:", len(flagged_drift))
    print(perf_df.to_string(index=False))


if __name__ == "__main__":
    main()
