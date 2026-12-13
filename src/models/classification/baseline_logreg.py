"""Logistic Regression baseline: profile-only vs profile + simulated behavior.

Variants: products_number as numeric vs one-hot, and no class weights vs class_weight="balanced".
Fits on train, picks the threshold that maximizes F1 on validation (placeholder until the
retention cost model from Member 2 is available), and reports held-out test metrics.
Outputs: reports/classification/baseline_logreg_metrics.json and .md
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline

from common import REPORTS_DIR, TARGET, build_preprocessor, feature_sets, load_modeling_frame, load_metadata


def max_f1_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])


def evaluate(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "flagged_share": float(predicted.mean()),
    }


def main() -> None:
    seed = load_metadata()["config"]["split_seed"]
    frame = load_modeling_frame()
    parts = {name: frame[frame["split"] == name] for name in ("train", "validation", "test")}

    variants = [
        {"products_encoding": "numeric", "class_weight": None},
        {"products_encoding": "onehot", "class_weight": None},
        {"products_encoding": "onehot", "class_weight": "balanced"},
    ]
    results = []
    for variant in variants:
        for set_name, columns in feature_sets().items():
            model = make_pipeline(
                build_preprocessor(columns, onehot_products=variant["products_encoding"] == "onehot"),
                LogisticRegression(max_iter=2000, class_weight=variant["class_weight"], random_state=seed),
            )
            model.fit(parts["train"][columns], parts["train"][TARGET])

            val_scores = model.predict_proba(parts["validation"][columns])[:, 1]
            threshold = max_f1_threshold(parts["validation"][TARGET], val_scores)
            for split_name in ("validation", "test"):
                scores = model.predict_proba(parts[split_name][columns])[:, 1]
                results.append({
                    "model": "logistic_regression", **variant, "feature_set": set_name,
                    "n_features_in": len(columns), "split": split_name,
                    "n": len(scores), "positives": int(parts[split_name][TARGET].sum()),
                    "threshold": threshold, "threshold_rule": "max F1 on validation",
                    **evaluate(parts[split_name][TARGET], scores, threshold),
                })

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "baseline_logreg_metrics.json").write_text(json.dumps(results, indent=2))
    table = pd.DataFrame(results)
    table["class_weight"] = table["class_weight"].fillna("none")
    shown = ["products_encoding", "class_weight", "feature_set", "split", "n", "positives", "threshold", "roc_auc", "pr_auc",
             "precision", "recall", "f1", "flagged_share"]
    table = table.sort_values(["split", "feature_set"], key=lambda c: c.map({"validation": 0, "test": 1}).fillna(c) if c.name == "split" else c, kind="stable")
    md = table[shown].round(4).to_markdown(index=False) if _has_tabulate() else table[shown].round(4).to_string(index=False)
    (REPORTS_DIR / "baseline_logreg_metrics.md").write_text(
        "# Logistic Regression baseline\n\n"
        "Train on `train`, threshold = max F1 on `validation`, report on held-out `test`.\n"
        "Variants: `products_number` numeric vs one-hot; class weights none vs balanced. Split: `data/splits/splits.csv`.\n\n" + md + "\n"
    )
    print(table[shown].round(4).to_string(index=False))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
