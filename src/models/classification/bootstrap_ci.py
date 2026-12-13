"""Bootstrap 95% confidence intervals for held-out test metrics.

- Resamples the 2,000 test customers with replacement (B = 2,000, seed = split_seed) and
  recomputes ROC-AUC, PR-AUC, precision, recall and F1 for every configuration. Thresholds stay
  fixed at the values chosen on validation, so the intervals reflect test-sample uncertainty only.
- Paired differences: every configuration is evaluated on the same resampled customers as the
  final model, so a difference whose interval excludes 0 is unlikely to be sampling noise.

Inputs:  reports/classification/model_test_scores.csv and model_comparison.json (compare_models.py)
Outputs: reports/classification/bootstrap_ci.{json,md}
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from common import REPORTS_DIR, TARGET, load_labels, load_metadata

REFERENCE = ("xgboost", "none", "profile_only")  # final model
METRICS = ("roc_auc", "pr_auc", "precision", "recall", "f1")


def bootstrap_metrics(y: np.ndarray, scores: np.ndarray, threshold: float, idx: np.ndarray) -> dict:
    """Metric arrays of length B, one value per resample (rows of idx)."""
    yb, sb = y[idx], scores[idx]
    pos = yb == 1
    n_pos, n_neg = pos.sum(1), (~pos).sum(1)
    ranks = rankdata(sb, axis=1)  # Mann-Whitney form of ROC-AUC, average ranks for ties
    roc = ((ranks * pos).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    pr = np.array([average_precision_score(yb[i], sb[i]) for i in range(len(idx))])
    flagged = sb >= threshold
    tp = (flagged & pos).sum(1)
    precision = np.where(flagged.sum(1) > 0, tp / np.maximum(flagged.sum(1), 1), 0.0)
    recall = tp / n_pos
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-15), 0.0)
    return {"roc_auc": roc, "pr_auc": pr, "precision": precision, "recall": recall, "f1": f1}


def ci(values: np.ndarray) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    seed = load_metadata()["config"]["split_seed"]
    comparison = {(r["model"], r["treatment"], r["feature_set"]): r
                  for r in json.loads((REPORTS_DIR / "model_comparison.json").read_text())}
    scores = pd.read_csv(REPORTS_DIR / "model_test_scores.csv")
    labels = load_labels()

    ids = np.sort(scores["customer_id"].unique())
    y = labels.loc[ids].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(args.n_boot, len(ids)))

    boot = {}
    for key, group in scores.groupby(["model", "treatment", "feature_set"], sort=False):
        s = group.set_index("customer_id").loc[ids, "score"].to_numpy()
        row = comparison[key]
        point = {m: row[f"test_{m}"] for m in METRICS}
        boot[key] = {"point": point, "samples": bootstrap_metrics(y, s, row["threshold"], idx)}
        # sanity: bootstrap centre should sit near the full-sample estimate
        assert abs(np.median(boot[key]["samples"]["roc_auc"]) - point["roc_auc"]) < 0.01, key

    ref = boot[REFERENCE]["samples"]
    results = []
    for key, b in boot.items():
        entry = {"model": key[0], "treatment": key[1], "feature_set": key[2]}
        for m in METRICS:
            entry[m] = b["point"][m]
            entry[f"{m}_ci"] = ci(b["samples"][m])
            if key != REFERENCE:
                diff = b["samples"][m] - ref[m]
                entry[f"{m}_diff_vs_final"] = b["point"][m] - boot[REFERENCE]["point"][m]
                entry[f"{m}_diff_ci"] = ci(diff)
        results.append(entry)

    out = {"n_boot": args.n_boot, "seed": seed, "n_test": int(len(ids)), "test_positives": int(y.sum()),
           "reference": dict(zip(("model", "treatment", "feature_set"), REFERENCE)), "results": results}
    (REPORTS_DIR / "bootstrap_ci.json").write_text(json.dumps(out, indent=2))

    def fmt(v, lo_hi):
        return f"{v:.3f} [{lo_hi[0]:.3f}, {lo_hi[1]:.3f}]"

    lines = [
        "# Bootstrap 95% confidence intervals (held-out test)\n",
        f"{args.n_boot} resamples of the {len(ids)} test customers ({int(y.sum())} churners), seed {seed}. "
        "Thresholds fixed at their validation values. Percentile intervals.\n",
        "## Metrics with 95% CI\n",
        "| model | treatment | feature set | " + " | ".join(METRICS) + " |",
        "|---|---|---|" + "---|" * len(METRICS),
    ]
    for r in results:
        lines.append(f"| {r['model']} | {r['treatment']} | {r['feature_set']} | "
                     + " | ".join(fmt(r[m], r[f"{m}_ci"]) for m in METRICS) + " |")
    lines += [
        "\n## Paired difference vs final model (" + " / ".join(REFERENCE) + ")\n",
        "Positive = better than the final model. `*` = 95% CI excludes 0.\n",
        "| model | treatment | feature set | " + " | ".join(f"Δ {m}" for m in METRICS) + " |",
        "|---|---|---|" + "---|" * len(METRICS),
    ]
    for r in results:
        if (r["model"], r["treatment"], r["feature_set"]) == REFERENCE:
            continue
        cells = []
        for m in METRICS:
            lo, hi = r[f"{m}_diff_ci"]
            star = "*" if lo > 0 or hi < 0 else ""
            cells.append(f"{r[f'{m}_diff_vs_final']:+.3f} [{lo:+.3f}, {hi:+.3f}]{star}")
        lines.append(f"| {r['model']} | {r['treatment']} | {r['feature_set']} | " + " | ".join(cells) + " |")
    (REPORTS_DIR / "bootstrap_ci.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
