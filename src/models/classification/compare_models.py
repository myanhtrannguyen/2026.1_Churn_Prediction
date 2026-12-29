"""Compare Logistic Regression, Random Forest and XGBoost on the published split.

Grid: 3 models x 3 imbalance treatments (none, class weights, training-fold SMOTENC)
      x 2 feature sets (profile_only, profile_plus_behavior) = 18 configurations.

For each configuration:
  1. Tune hyperparameters with RandomizedSearchCV on `train` only (5-fold stratified CV,
     scoring = average precision). SMOTENC sits inside the pipeline, so it only ever sees the
     training part of each fold.
  2. Refit the best setting on all of `train`.
  3. Pick the threshold that maximizes F1 on `validation` (placeholder until the retention
     cost model is agreed).
  4. Report validation and held-out `test` metrics. Test is never used for any choice.

Outputs: reports/classification/model_comparison.{json,md}
         reports/classification/model_test_scores.csv (per-customer test scores, for bootstrap_ci.py)
Run:     .venv/bin/python src/models/classification/compare_models.py [--n-iter 25]
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd
from imblearn.over_sampling import SMOTENC
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from baseline_logreg import evaluate
from thresholds import max_f1_threshold
from common import REPORTS_DIR, TARGET, build_model_pipeline, feature_sets, load_metadata, load_modeling_frame

TREATMENTS = ("none", "class_weight", "smote")


def make_estimator(model: str, treatment: str, neg_pos_ratio: float, seed: int):
    weighted = treatment == "class_weight"
    if model == "logistic_regression":
        return LogisticRegression(max_iter=5000, class_weight="balanced" if weighted else None, random_state=seed)
    if model == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced" if weighted else None, n_jobs=1, random_state=seed,
        )
    if model == "xgboost":
        return XGBClassifier(
            tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=seed,
            scale_pos_weight=neg_pos_ratio if weighted else 1.0,
        )
    raise ValueError(model)


SEARCH_SPACES = {
    "logistic_regression": {"model__alpha": loguniform(1e-2, 1e3)},  # alpha = 1/C (sklearn >= 1.10)
    "random_forest": {
        "model__max_depth": [None, 4, 6, 8, 10, 14],
        "model__min_samples_leaf": randint(1, 30),
        "model__max_features": ["sqrt", 0.3, 0.5, 0.8],
    },
    "xgboost": {
        "model__n_estimators": randint(100, 600),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 11),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__reg_lambda": loguniform(0.1, 10),
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-iter", type=int, default=25, help="random-search candidates per configuration")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    seed = load_metadata()["config"]["split_seed"]
    frame = load_modeling_frame()
    parts = {name: frame[frame["split"] == name] for name in ("train", "validation", "test")}
    y_train = parts["train"][TARGET]
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    results = []
    score_rows = []
    for model_name in SEARCH_SPACES:
        for treatment in TREATMENTS:
            for set_name, columns in feature_sets().items():
                started = time.perf_counter()
                pipeline = build_model_pipeline(
                    columns, make_estimator(model_name, treatment, neg_pos_ratio, seed),
                    sampler=(lambda **kw: SMOTENC(random_state=seed, **kw)) if treatment == "smote" else None,
                )
                search = RandomizedSearchCV(
                    pipeline, SEARCH_SPACES[model_name], n_iter=args.n_iter, scoring="average_precision",
                    cv=cv, n_jobs=args.n_jobs, random_state=seed, refit=True,
                )
                search.fit(parts["train"][columns], y_train)
                best = search.best_estimator_

                val_scores = best.predict_proba(parts["validation"][columns])[:, 1]
                threshold = max_f1_threshold(parts["validation"][TARGET], val_scores)
                row = {
                    "model": model_name, "treatment": treatment, "feature_set": set_name,
                    "cv_pr_auc": float(search.best_score_), "threshold": threshold,
                    "best_params": {k.removeprefix("model__"): (v.item() if hasattr(v, "item") else v)
                                    for k, v in search.best_params_.items()},
                    "seconds": round(time.perf_counter() - started, 1),
                }
                for split_name in ("validation", "test"):
                    scores = best.predict_proba(parts[split_name][columns])[:, 1]
                    metrics = evaluate(parts[split_name][TARGET], scores, threshold)
                    row.update({f"{split_name}_{k}": v for k, v in metrics.items()})
                    if split_name == "test":
                        score_rows.append(pd.DataFrame({
                            "customer_id": parts["test"].index, "model": model_name, "treatment": treatment,
                            "feature_set": set_name, "score": scores,
                        }))
                results.append(row)
                print(f"{model_name:20s} {treatment:12s} {set_name:22s} "
                      f"val PR-AUC {row['validation_pr_auc']:.4f}  test ROC-AUC {row['test_roc_auc']:.4f}  "
                      f"({row['seconds']}s)", flush=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "model_comparison.json").write_text(json.dumps(results, indent=2))
    pd.concat(score_rows).to_csv(REPORTS_DIR / "model_test_scores.csv", index=False, float_format="%.6f")

    table = pd.DataFrame(results)
    best_row = table.sort_values("validation_pr_auc", ascending=False).iloc[0]
    cols = ["model", "treatment", "feature_set", "cv_pr_auc", "validation_pr_auc", "threshold",
            "test_roc_auc", "test_pr_auc", "test_precision", "test_recall", "test_f1", "test_flagged_share"]
    shown = table[cols].round(4)
    header = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in shown.itertuples(index=False))
    (REPORTS_DIR / "model_comparison.md").write_text(
        "# Model comparison\n\n"
        f"Hyperparameters: RandomizedSearchCV, {args.n_iter} candidates, 5-fold stratified CV on `train`, "
        "scoring = average precision. SMOTENC is applied inside training folds only. "
        "Threshold = max F1 on `validation`. Test metrics are held out.\n\n"
        f"Best by validation PR-AUC: **{best_row['model']} / {best_row['treatment']} / {best_row['feature_set']}** "
        f"(test ROC-AUC {best_row['test_roc_auc']:.4f}, test PR-AUC {best_row['test_pr_auc']:.4f}).\n\n"
        + header + body
    )
    print("\n" + shown.to_string(index=False))
    print(f"\nBest by validation PR-AUC: {best_row['model']} / {best_row['treatment']} / {best_row['feature_set']}")


if __name__ == "__main__":
    main()
