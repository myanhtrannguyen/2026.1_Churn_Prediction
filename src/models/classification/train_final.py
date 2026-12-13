"""Fit and save the final churn classifier.

Model: XGBoost, no imbalance treatment, profile_only features, hyperparameters taken from
reports/classification/model_comparison.json (tuned by 5-fold CV on train).

- Fit on `train` only, so the threshold chosen on `validation` stays valid for this model.
- Threshold: max F1 on validation by default, or the cost-based rule when --clv,
  --contact-cost and --success-rate are given (see thresholds.py).
- Evaluate once on held-out `test`.

Outputs:
  models/classification/churn_model.joblib        fitted sklearn Pipeline (preprocessing + XGBoost)
  models/classification/churn_model_metadata.json threshold, risk bands, input schema, metrics, versions
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import date

import joblib
import sklearn
import xgboost
from xgboost import XGBClassifier

from baseline_logreg import evaluate
from common import (
    BINARY, ONEHOT, REPO_ROOT, REPORTS_DIR, TARGET, build_model_pipeline, feature_sets,
    load_metadata, load_modeling_frame,
)
from thresholds import cost_based_threshold, max_f1_threshold

MODEL_DIR = REPO_ROOT / "models" / "classification"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METADATA_PATH = MODEL_DIR / "churn_model_metadata.json"
CHOSEN = {"model": "xgboost", "treatment": "none", "feature_set": "profile_only"}
MODEL_VERSION = "churn-xgb-profile-v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clv", type=float, help="customer lifetime value saved per retained churner (EUR)")
    parser.add_argument("--contact-cost", type=float, help="cost per contacted customer incl. incentive (EUR)")
    parser.add_argument("--success-rate", type=float, help="share of contacted churners who are retained")
    parser.add_argument("--max-contact-share", type=float, help="optional capacity cap, e.g. 0.2")
    args = parser.parse_args()
    cost_args = (args.clv, args.contact_cost, args.success_rate)
    if any(v is not None for v in cost_args) and not all(v is not None for v in cost_args):
        parser.error("--clv, --contact-cost and --success-rate must be given together")

    seed = load_metadata()["config"]["split_seed"]
    comparison = json.loads((REPORTS_DIR / "model_comparison.json").read_text())
    chosen = next(r for r in comparison if all(r[k] == v for k, v in CHOSEN.items()))
    columns = feature_sets()[CHOSEN["feature_set"]]

    frame = load_modeling_frame()
    parts = {name: frame[frame["split"] == name] for name in ("train", "validation", "test")}

    estimator = XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=seed,
                              scale_pos_weight=1.0, **chosen["best_params"])
    model = build_model_pipeline(columns, estimator)
    model.fit(parts["train"][columns], parts["train"][TARGET])

    val_scores = model.predict_proba(parts["validation"][columns])[:, 1]
    if all(v is not None for v in cost_args):
        threshold = cost_based_threshold(parts["validation"][TARGET], val_scores, args.clv,
                                         args.contact_cost, args.success_rate, args.max_contact_share)
        rule = {"rule": "max expected net value on validation", "clv": args.clv,
                "contact_cost": args.contact_cost, "success_rate": args.success_rate,
                "max_contact_share": args.max_contact_share}
    else:
        threshold = max_f1_threshold(parts["validation"][TARGET], val_scores)
        rule = {"rule": "max F1 on validation (placeholder until retention costs are agreed)"}

    metrics = {}
    for split_name in ("validation", "test"):
        scores = model.predict_proba(parts[split_name][columns])[:, 1]
        metrics[split_name] = evaluate(parts[split_name][TARGET], scores, threshold)

    if rule["rule"].startswith("max F1"):
        # Same data, params and seed as the comparison run: results must reproduce exactly.
        assert abs(threshold - chosen["threshold"]) < 1e-9, (threshold, chosen["threshold"])
        assert abs(metrics["test"]["roc_auc"] - chosen["test_roc_auc"]) < 1e-9

    train_rate = float(parts["train"][TARGET].mean())
    metadata = {
        "model_version": MODEL_VERSION,
        "trained_on": str(date.today()),
        "model": CHOSEN, "hyperparameters": chosen["best_params"],
        "input_columns": columns,
        "categorical_values": {c: sorted(parts["train"][c].dropna().unique().tolist()) for c in ONEHOT if c in columns},
        "binary_columns": [c for c in BINARY if c in columns],
        "excluded_from_inputs": ["customer_id", "churn", "as_of_date", "batch_id"],
        "threshold": threshold, "threshold_rule": rule,
        # Risk bands for staff. high = flagged for retention action. The medium cut-off is the
        # training churn base rate: above it, a customer is riskier than average.
        "risk_bands": {"low": [0.0, train_rate], "medium": [train_rate, threshold], "high": [threshold, 1.0]},
        "train_churn_rate": train_rate,
        "metrics": metrics,
        "split": {"file": "data/splits/splits.csv", "fit_on": "train", "threshold_on": "validation",
                  "reported_on": "test"},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
        "label_caveat": ("Kaggle churn label; observation date and horizon unconfirmed. "
                         "'Churn next quarter' is a project objective, not a property of the data."),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Saved {MODEL_PATH.relative_to(REPO_ROOT)} and {METADATA_PATH.relative_to(REPO_ROOT)}")
    print(f"Threshold {threshold:.4f} ({rule['rule']})")
    for split_name, m in metrics.items():
        print(split_name, {k: round(v, 4) for k, v in m.items()})


if __name__ == "__main__":
    main()
