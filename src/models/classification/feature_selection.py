"""Feature selection with permutation importance, using training data only.

1. Start from all 23 model_input_columns (profile + simulated behavior).
2. Repeated stratified CV on `train` (5 folds x 2 repeats = 10 fits). In each fold, fit XGBoost
   (hyperparameters tuned for the full feature set in compare_models.py) on the fold's training
   part and measure permutation importance on its held-out part: the drop in PR-AUC when one
   original column is shuffled (10 shuffles). Shuffling raw columns keeps one-hot groups together.
3. Selection rule, fixed in advance: keep a feature if its importance is > 0 in at least
   80% of folds (8 of 10). Validation and test are not touched by the selection.
4. Retune XGBoost on the selected features (same search as compare_models.py), choose the threshold
   on validation, evaluate on test, and compare with the final model and the full feature set
   using paired bootstrap intervals on the same test resamples as bootstrap_ci.py.

Outputs: reports/classification/feature_selection.{json,md}
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold

from baseline_logreg import evaluate
from bootstrap_ci import METRICS, bootstrap_metrics, ci
from common import (
    PROFILE_FEATURES, REPORTS_DIR, TARGET, build_model_pipeline, feature_sets, load_metadata,
    load_modeling_frame,
)
from compare_models import SEARCH_SPACES, make_estimator
from thresholds import max_f1_threshold

N_SPLITS, N_REPEATS, N_PERMUTATIONS = 5, 2, 10
KEEP_SHARE = 0.8  # keep a feature if importance > 0 in >= 80% of folds
N_ITER, N_BOOT = 25, 2000


def main() -> None:
    seed = load_metadata()["config"]["split_seed"]
    frame = load_modeling_frame()
    parts = {name: frame[frame["split"] == name] for name in ("train", "validation", "test")}
    X_train, y_train = parts["train"], parts["train"][TARGET]
    neg_pos = float((y_train == 0).sum() / (y_train == 1).sum())
    all_columns = feature_sets()["profile_plus_behavior"]

    comparison = json.loads((REPORTS_DIR / "model_comparison.json").read_text())
    def row(fs):
        return next(r for r in comparison
                    if r["model"] == "xgboost" and r["treatment"] == "none" and r["feature_set"] == fs)
    full_params = row("profile_plus_behavior")["best_params"]

    # --- 1-3: fold-wise permutation importance on train only -----------------------------------
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=seed)
    fold_importance = []
    for fold, (fit_idx, held_idx) in enumerate(cv.split(X_train, y_train)):
        model = build_model_pipeline(all_columns, make_estimator("xgboost", "none", neg_pos, seed))
        model.set_params(**{f"model__{k}": v for k, v in full_params.items()})
        model.fit(X_train.iloc[fit_idx][all_columns], y_train.iloc[fit_idx])
        result = permutation_importance(
            model, X_train.iloc[held_idx][all_columns], y_train.iloc[held_idx],
            scoring="average_precision", n_repeats=N_PERMUTATIONS, random_state=seed + fold, n_jobs=-1,
        )
        fold_importance.append(pd.Series(result.importances_mean, index=all_columns, name=fold))
    imp = pd.concat(fold_importance, axis=1)  # features x folds

    summary = pd.DataFrame({
        "mean_importance": imp.mean(axis=1), "std_importance": imp.std(axis=1),
        "positive_share": (imp > 0).mean(axis=1),
        "source": ["profile" if c in PROFILE_FEATURES else "simulated behavior" for c in all_columns],
    }).sort_values("mean_importance", ascending=False)
    summary["selected"] = summary["positive_share"] >= KEEP_SHARE
    selected = [c for c in all_columns if summary.loc[c, "selected"]]  # keep original column order
    print(summary.round(4).to_string())
    print(f"\nSelected {len(selected)} of {len(all_columns)}: {selected}")

    # --- 4: retune on selected features, threshold on validation, evaluate on test ------------
    search = RandomizedSearchCV(
        build_model_pipeline(selected, make_estimator("xgboost", "none", neg_pos, seed)),
        SEARCH_SPACES["xgboost"], n_iter=N_ITER, scoring="average_precision",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed), n_jobs=-1, random_state=seed,
    )
    search.fit(X_train[selected], y_train)
    best = search.best_estimator_
    val_scores = best.predict_proba(parts["validation"][selected])[:, 1]
    threshold = max_f1_threshold(parts["validation"][TARGET], val_scores)
    test_scores = best.predict_proba(parts["test"][selected])[:, 1]
    metrics = {
        "validation": evaluate(parts["validation"][TARGET], val_scores, threshold),
        "test": evaluate(parts["test"][TARGET], test_scores, threshold),
    }

    # --- paired bootstrap vs the final model and the full feature set -------------------------
    all_scores = pd.read_csv(REPORTS_DIR / "model_test_scores.csv")
    ids = np.sort(parts["test"].index.to_numpy())
    y = parts["test"].loc[ids, TARGET].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(N_BOOT, len(ids)))  # same as bootstrap_ci.py
    sel_boot = bootstrap_metrics(y, pd.Series(test_scores, index=parts["test"].index).loc[ids].to_numpy(),
                                 threshold, idx)
    comparisons = {}
    for fs in ("profile_only", "profile_plus_behavior"):
        ref = all_scores.query("model == 'xgboost' and treatment == 'none' and feature_set == @fs")
        ref_boot = bootstrap_metrics(y, ref.set_index("customer_id").loc[ids, "score"].to_numpy(),
                                     row(fs)["threshold"], idx)
        comparisons[fs] = {m: {"diff": metrics["test"][m] - row(fs)[f"test_{m}"],
                               "ci": ci(sel_boot[m] - ref_boot[m])} for m in METRICS}

    out = {
        "rule": f"keep if permutation importance (Δ PR-AUC) > 0 in >= {KEEP_SHARE:.0%} of "
                f"{N_SPLITS}x{N_REPEATS} CV folds on train",
        "importance": summary.reset_index(names="feature").to_dict("records"),
        "fold_importance": imp.reset_index(names="feature").to_dict("records"),
        "selected_features": selected,
        "dropped_features": [c for c in all_columns if c not in selected],
        "best_params": {k.removeprefix("model__"): (v.item() if hasattr(v, "item") else v)
                        for k, v in search.best_params_.items()},
        "cv_pr_auc": float(search.best_score_), "threshold": threshold, "metrics": metrics,
        "test_ci": {m: ci(sel_boot[m]) for m in METRICS},
        "paired_diff_vs": comparisons,
    }
    (REPORTS_DIR / "feature_selection.json").write_text(json.dumps(out, indent=2))

    lines = [
        "# Feature selection (permutation importance, train only)\n",
        f"Rule: {out['rule']}. Importance = mean drop in PR-AUC on the held-out fold when the column "
        f"is shuffled ({N_PERMUTATIONS} shuffles). Model: XGBoost with the hyperparameters tuned for the "
        "full feature set.\n",
        "| feature | source | mean Δ PR-AUC | std | folds > 0 | selected |",
        "|---|---|---:|---:|---:|---|",
    ]
    for f, r in summary.iterrows():
        lines.append(f"| {f} | {r['source']} | {r['mean_importance']:.4f} | {r['std_importance']:.4f} | "
                     f"{r['positive_share']:.0%} | {'yes' if r['selected'] else 'no'} |")
    lines += [
        f"\nSelected {len(selected)} of {len(all_columns)}: `{', '.join(selected)}`\n",
        f"## Selected-feature XGBoost (retuned, threshold {threshold:.4f} from validation)\n",
        "| split | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS),
    ]
    for split in ("validation", "test"):
        lines.append(f"| {split} | " + " | ".join(f"{metrics[split][m]:.3f}" for m in METRICS) + " |")
    lines.append("| test 95% CI | " + " | ".join(f"[{out['test_ci'][m][0]:.3f}, {out['test_ci'][m][1]:.3f}]"
                                                 for m in METRICS) + " |")
    lines += ["\n## Paired test difference (selected minus reference), 95% CI\n",
              "| reference | " + " | ".join(f"Δ {m}" for m in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for fs, c in comparisons.items():
        lines.append(f"| xgboost / none / {fs} | " + " | ".join(
            f"{c[m]['diff']:+.3f} [{c[m]['ci'][0]:+.3f}, {c[m]['ci'][1]:+.3f}]" for m in METRICS) + " |")
    (REPORTS_DIR / "feature_selection.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-12:]))


if __name__ == "__main__":
    main()
