"""Fit and save the final churn classifier.

Model: XGBoost, no imbalance treatment, profile_only features, hyperparameters taken from
reports/classification/model_comparison.json (tuned by 5-fold CV on train).

- Fit on `train` only, so the threshold chosen on `validation` stays valid for this model.
- Calibration: checked on `validation` (see calibration.py / reports/classification/calibration.md).
  Raw logloss-trained XGBoost is already well calibrated; post-hoc calibrators do not improve
  validation Brier or log-loss significantly, so probabilities are kept uncalibrated.
- Threshold: Member 2's per-customer retention economics on `validation` by default
  (--threshold-rule business, --econ-case base; see thresholds.py and src/analytics/kpi.py).
  Also supports --threshold-rule max-f1 or custom scalar --clv / --contact-cost / --success-rate,
  plus optional --max-contact-share capacity cap.
- Evaluate once on held-out `test`.

Outputs:
  models/classification/churn_model.joblib        fitted sklearn Pipeline (preprocessing + XGBoost)
  models/classification/churn_model_metadata.json threshold, risk bands, input schema, metrics, versions
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost
from xgboost import XGBClassifier

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analytics import kpi  # noqa: E402
from analytics.kpi import EconomicsParams  # noqa: E402
from baseline_logreg import evaluate  # noqa: E402
from calibration import calibration_summary  # noqa: E402
from common import (  # noqa: E402
    BINARY,
    ONEHOT,
    REPO_ROOT,
    REPORTS_DIR,
    TARGET,
    build_model_pipeline,
    feature_sets,
    load_metadata,
    load_modeling_frame,
)
from thresholds import (  # noqa: E402
    build_risk_bands,
    business_optimal_threshold,
    business_threshold_curve,
    cost_based_threshold,
    customer_economics,
    max_f1_threshold,
)

MODEL_DIR = REPO_ROOT / "models" / "classification"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METADATA_PATH = MODEL_DIR / "churn_model_metadata.json"
CHOSEN = {"model": "xgboost", "treatment": "none", "feature_set": "profile_only"}
MODEL_VERSION = "churn-xgb-profile-v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--threshold-rule",
        choices=("business", "max-f1"),
        default="business",
        help="operating threshold rule on validation (default: Member 2 per-customer retention economics)",
    )
    parser.add_argument(
        "--econ-case",
        choices=("low", "base", "high"),
        default="base",
        help="Member 2 assumption scenario for --threshold-rule business (default: base)",
    )
    parser.add_argument("--clv", type=float, help="custom flat CLV saved per retained churner (EUR)")
    parser.add_argument("--contact-cost", type=float, help="custom flat cost per contacted customer (EUR)")
    parser.add_argument("--success-rate", type=float, help="custom offer success rate (0-1)")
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
    train_rate = float(parts["train"][TARGET].mean())

    estimator = XGBClassifier(
        tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=seed,
        scale_pos_weight=1.0, **chosen["best_params"],
    )
    model = build_model_pipeline(columns, estimator)
    model.fit(parts["train"][columns], parts["train"][TARGET])

    val_scores = model.predict_proba(parts["validation"][columns])[:, 1]
    econ_params: EconomicsParams | None = None

    if all(v is not None for v in cost_args):
        threshold = cost_based_threshold(
            parts["validation"][TARGET], val_scores, args.clv,
            args.contact_cost, args.success_rate, args.max_contact_share,
        )
        rule = {
            "rule": "max expected net value on validation (custom flat economics)",
            "clv": args.clv,
            "contact_cost": args.contact_cost,
            "success_rate": args.success_rate,
            "max_contact_share": args.max_contact_share,
        }
    elif args.threshold_rule == "max-f1":
        threshold = max_f1_threshold(parts["validation"][TARGET], val_scores)
        rule = {"rule": "max F1 on validation (statistical placeholder)"}
    else:
        econ_params = EconomicsParams.from_case(args.econ_case)
        val_econ = customer_economics(parts["validation"], train_rate, econ_params)
        val_curve = business_threshold_curve(
            parts["validation"][TARGET],
            val_scores,
            val_econ["clv_eur"],
            val_econ["contact_cost_eur"],
            econ_params,
            max_contact_share=args.max_contact_share,
        )
        threshold = business_optimal_threshold(val_curve)
        rule = {
            "rule": "max expected net value on validation (Member 2 per-customer economics, 0.01 grid)",
            "economics_source": "src/analytics/config.py + src/analytics/kpi.py",
            "case": args.econ_case,
            "clv_churn_rate": train_rate,
            "assumptions": econ_params.__dict__,
            "max_contact_share": args.max_contact_share,
        }

    metrics = {}
    business_metrics = {}
    calibration_metrics = {}
    eval_params = econ_params or EconomicsParams.from_case("base")
    for split_name in ("validation", "test"):
        split_df = parts[split_name]
        scores = model.predict_proba(split_df[columns])[:, 1]
        metrics[split_name] = evaluate(split_df[TARGET], scores, threshold)
        econ = customer_economics(split_df, train_rate, eval_params)
        business_metrics[split_name] = kpi.campaign_outcome(
            split_df[TARGET], pd.Series(scores, index=split_df.index),
            econ["clv_eur"], econ["contact_cost_eur"], threshold, eval_params,
        )
        cal = calibration_summary(split_df[TARGET].to_numpy(), scores)
        calibration_metrics[split_name] = {
            k: cal[k]
            for k in (
                "obs_rate", "mean_pred", "brier", "brier_skill_score", "log_loss",
                "ece_quantile_10", "ece_uniform_10", "calibration_slope", "calibration_intercept",
            )
        }

    # Same data, params and seed as the comparison run: ranking must reproduce exactly.
    assert abs(metrics["test"]["roc_auc"] - chosen["test_roc_auc"]) < 1e-9
    if args.threshold_rule == "max-f1" and not all(v is not None for v in cost_args):
        assert abs(threshold - chosen["threshold"]) < 1e-9, (threshold, chosen["threshold"])

    risk_bands = build_risk_bands(threshold, train_rate)
    metadata = {
        "model_version": MODEL_VERSION,
        "trained_on": str(date.today()),
        "model": CHOSEN,
        "hyperparameters": chosen["best_params"],
        "input_columns": columns,
        "categorical_values": {
            c: sorted(parts["train"][c].dropna().unique().tolist()) for c in ONEHOT if c in columns
        },
        "binary_columns": [c for c in BINARY if c in columns],
        "excluded_from_inputs": ["customer_id", "churn", "as_of_date", "batch_id"],
        "threshold": threshold,
        "threshold_rule": rule,
        "risk_bands": risk_bands,
        "train_churn_rate": train_rate,
        "metrics": metrics,
        "business_metrics": business_metrics,
        "calibration": {
            "recalibrated": False,
            "decision": "Keep raw XGBoost probabilities (well calibrated on validation; post-hoc calibrators do not improve Brier or log-loss significantly).",
            "report": "reports/classification/calibration.md",
            **calibration_metrics,
        },
        "split": {
            "file": "data/splits/splits.csv",
            "fit_on": "train",
            "threshold_on": "validation",
            "reported_on": "test",
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "label_caveat": (
            "Kaggle churn label; observation date and horizon unconfirmed. "
            "'Churn next quarter' is a project objective, not a property of the data."
        ),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {MODEL_PATH.relative_to(REPO_ROOT)} and {METADATA_PATH.relative_to(REPO_ROOT)}")
    print(f"Threshold {threshold:.4f} ({rule['rule']})")
    print(f"Risk bands: {risk_bands}")
    for split_name, m in metrics.items():
        bm = business_metrics[split_name]
        print(
            split_name,
            {k: round(v, 4) for k, v in m.items()},
            f"| net=EUR {bm['net_value_eur']:,.0f}, ROI={bm['roi']:.2f}x",
        )


if __name__ == "__main__":
    main()
