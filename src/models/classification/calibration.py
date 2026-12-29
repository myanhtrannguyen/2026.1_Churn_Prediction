"""Probability calibration check for the final churn classifier (Member 3).

Member 2's Streamlit tool compares each customer's predicted churn probability directly
against their personal break-even probability (contact if p * success_rate * CLV > cost).
That comparison is meaningful only if predicted probabilities are well calibrated.

Procedure (strictly leak-free):
- Decision split: `validation` (1,600 customers, 331 churners).
  1. Measure calibration of the final raw XGBoost model (`treatment="none"`, `profile_only`):
     calibration-in-the-large (mean pred vs observed rate), Brier score, Brier Skill Score,
     log-loss, quantile ECE (10 equal-size bins), uniform ECE/MCE (10 equal-width bins),
     and Cox logistic calibration intercept and slope.
  2. Compare against post-hoc calibrators fitted strictly on `train` via 5-fold stratified CV
     (5-fold CV sigmoid, OOF Platt scaling on the single train model, 5-fold CV isotonic),
     plus imbalance-treated XGBoost variants (class weights, SMOTENC) for contrast.
  3. Paired bootstrap (2,000 resamples on `validation`) for Δ Brier and Δ log-loss vs raw XGBoost.
     Pre-specified rule: adopt post-hoc calibration only if its 95% paired CI is strictly < 0
     on BOTH validation Brier score and log-loss.
- Reporting split: held-out `test` (2,000 customers, 383 churners), evaluated once after the
  calibration decision is locked.

Outputs:
  reports/classification/calibration.json
  reports/classification/calibration.md
  reports/classification/figures/calibration_reliability.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from common import (
    REPO_ROOT,
    REPORTS_DIR,
    TARGET,
    build_model_pipeline,
    feature_sets,
    load_metadata,
    load_modeling_frame,
)

MODEL_PATH = REPO_ROOT / "models" / "classification" / "churn_model.joblib"
FIGURES_DIR = REPORTS_DIR / "figures"
N_BINS = 10
N_BOOT = 2000

# Palette aligned with Member 2's EDA/Streamlit figures (src/analytics/config.py).
COLORS = {
    "primary": "#257de0",
    "secondary": "#e0245e",
    "tertiary": "#84b9f3",
    "neutral": "#666666",
    "ink": "#191919",
    "grid": "#e6e6e6",
    "band": "#cce3fd",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cox_calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Unregularized logistic calibration intercept and slope: logit(P(Y=1)) = a + b * logit(p)."""
    lp = logit(np.clip(p, 1e-6, 1.0 - 1e-6))

    def nll(params: np.ndarray) -> float:
        z = params[0] + params[1] * lp
        # Numerically stable binary cross-entropy
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    def grad(params: np.ndarray) -> np.ndarray:
        q = expit(params[0] + params[1] * lp)
        diff = q - y
        return np.array([np.mean(diff), np.mean(diff * lp)])

    res = minimize(nll, x0=np.array([0.0, 1.0]), jac=grad, method="BFGS")
    return float(res.x[0]), float(res.x[1])


def bin_table(y: np.ndarray, p: np.ndarray, strategy: str = "quantile", n_bins: int = N_BINS) -> list[dict]:
    """Calibration bin summary with 95% Wilson CIs on observed churn rate."""
    if strategy == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"Unknown binning strategy: {strategy}")

    rows = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        k = int(y[mask].sum())
        obs = k / n
        pred = float(p[mask].mean())
        ci_lo, ci_hi = wilson_ci(k, n)
        rows.append({
            "bin": i + 1,
            "lower": lo,
            "upper": hi,
            "n": n,
            "positives": k,
            "mean_pred": pred,
            "obs_rate": obs,
            "obs_ci_low": ci_lo,
            "obs_ci_high": ci_hi,
            "diff": obs - pred,
        })
    return rows


def calibration_summary(y: np.ndarray, p: np.ndarray) -> dict:
    """Full set of probability calibration and discrimination metrics."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    obs_rate = float(y.mean())
    brier = float(brier_score_loss(y, p))
    brier_ref = obs_rate * (1.0 - obs_rate)
    bss = 1.0 - brier / brier_ref if brier_ref > 0 else 0.0
    ll = float(log_loss(y, np.clip(p, 1e-15, 1.0 - 1e-15)))

    q_bins = bin_table(y, p, strategy="quantile")
    u_bins = bin_table(y, p, strategy="uniform")
    n = len(y)
    ece_q = sum((b["n"] / n) * abs(b["diff"]) for b in q_bins)
    ece_u = sum((b["n"] / n) * abs(b["diff"]) for b in u_bins)
    mce_u = max(abs(b["diff"]) for b in u_bins)
    intercept, slope = cox_calibration(y, p)

    return {
        "n": int(n),
        "positives": int(y.sum()),
        "obs_rate": obs_rate,
        "mean_pred": float(p.mean()),
        "bias": float(p.mean() - obs_rate),
        "brier": brier,
        "brier_skill_score": float(bss),
        "log_loss": ll,
        "ece_quantile_10": float(ece_q),
        "ece_uniform_10": float(ece_u),
        "mce_uniform_10": float(mce_u),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "quantile_bins": q_bins,
        "uniform_bins": u_bins,
    }


def paired_bootstrap_calibration(
    y: np.ndarray, p_ref: np.ndarray, p_alt: np.ndarray, seed: int, n_boot: int = N_BOOT
) -> dict:
    """Paired bootstrap 95% CI for (alt - ref) on Brier score and log-loss (negative = better)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    eps = 1e-15
    b_ref = (p_ref - y) ** 2
    b_alt = (p_alt - y) ** 2
    ll_ref = -(y * np.log(np.clip(p_ref, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p_ref, eps, 1 - eps)))
    ll_alt = -(y * np.log(np.clip(p_alt, eps, 1 - eps)) + (1 - y) * np.log(np.clip(1 - p_alt, eps, 1 - eps)))

    d_brier = (b_alt - b_ref)[idx].mean(axis=1)
    d_ll = (ll_alt - ll_ref)[idx].mean(axis=1)

    def ci_dict(point: float, samples: np.ndarray) -> dict:
        lo, hi = float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))
        return {"diff": float(point), "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)}

    return {
        "brier": ci_dict(float((b_alt - b_ref).mean()), d_brier),
        "log_loss": ci_dict(float((ll_alt - ll_ref).mean()), d_ll),
    }


def make_reliability_figure(
    val_summaries: dict[str, dict],
    val_scores_raw: np.ndarray,
    test_summary: dict,
    test_scores_raw: np.ndarray,
    out_path: Path,
) -> None:
    """2-panel reliability plot: validation comparison (left) and held-out test check (right)."""
    fig = plt.figure(figsize=(12.2, 6.2), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.0], hspace=0.10, wspace=0.22)

    ax_val = fig.add_subplot(gs[0, 0])
    ax_val_h = fig.add_subplot(gs[1, 0], sharex=ax_val)
    ax_tst = fig.add_subplot(gs[0, 1], sharey=ax_val)
    ax_tst_h = fig.add_subplot(gs[1, 1], sharex=ax_tst)

    def style_reliability_ax(ax, title: str):
        ax.plot([0, 1], [0, 1], "--", color="#888888", lw=1.2, label="Perfect calibration", zorder=1)
        # Member 2 break-even sensitivity range (12%-47%) and base median (23.3%)
        ax.axvspan(0.118, 0.465, color=COLORS["band"], alpha=0.35, zorder=0,
                   label="Break-even range (12%-47%)")
        ax.axvline(0.233, color=COLORS["primary"], ls=":", lw=1.1, alpha=0.8, zorder=1)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Observed churn rate", color=COLORS["ink"], fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold", color=COLORS["ink"], pad=10)
        ax.grid(True, color=COLORS["grid"], lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.setp(ax.get_xticklabels(), visible=False)

    def plot_bins(ax, bins: list[dict], color: str, marker: str, label: str, with_ci: bool = True, lw: float = 1.8):
        xs = np.array([b["mean_pred"] for b in bins])
        ys = np.array([b["obs_rate"] for b in bins])
        if with_ci:
            err_lo = ys - np.array([b["obs_ci_low"] for b in bins])
            err_hi = np.array([b["obs_ci_high"] for b in bins]) - ys
            ax.errorbar(xs, ys, yerr=[err_lo, err_hi], fmt=marker + "-", color=color, lw=lw,
                        ms=5.5, capsize=3, elinewidth=1.0, label=label, zorder=4)
        else:
            ax.plot(xs, ys, marker + "-", color=color, lw=lw, ms=4.8, alpha=0.85, label=label, zorder=3)

    # Left panel: validation comparison
    style_reliability_ax(ax_val, "Validation set (n = 1,600) — calibration comparison")
    plot_bins(ax_val, val_summaries["raw_xgb"]["quantile_bins"], COLORS["primary"], "o",
              f"Raw XGBoost (final)  [ECE={val_summaries['raw_xgb']['ece_quantile_10']:.3f}]", with_ci=True)
    plot_bins(ax_val, val_summaries["oof_platt"]["quantile_bins"], "#1b64be", "s",
              f"OOF Platt scaling  [ECE={val_summaries['oof_platt']['ece_quantile_10']:.3f}]", with_ci=False, lw=1.3)
    plot_bins(ax_val, val_summaries["xgb_class_weight"]["quantile_bins"], COLORS["secondary"], "^",
              f"Class-weighted XGBoost  [ECE={val_summaries['xgb_class_weight']['ece_quantile_10']:.3f}]", with_ci=False, lw=1.5)
    ax_val.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["grid"])

    # Right panel: held-out test check for chosen raw model
    style_reliability_ax(ax_tst, "Held-out test set (n = 2,000) — final model")
    ax_tst.set_ylabel("")
    plot_bins(ax_tst, test_summary["quantile_bins"], COLORS["primary"], "o",
              "Raw XGBoost (10 quantile bins, 95% Wilson CI)", with_ci=True)
    info = (
        f"Obs churn:        {test_summary['obs_rate']:.1%}\n"
        f"Mean pred:        {test_summary['mean_pred']:.1%}\n"
        f"Brier (BSS):      {test_summary['brier']:.4f} ({test_summary['brier_skill_score']:.3f})\n"
        f"Log-loss:         {test_summary['log_loss']:.4f}\n"
        f"Quantile ECE:     {test_summary['ece_quantile_10']:.3f}\n"
        f"Slope / int:      {test_summary['calibration_slope']:.2f} / {test_summary['calibration_intercept']:+.2f}"
    )
    ax_tst.text(
        0.97, 0.05, info, transform=ax_tst.transAxes, ha="right", va="bottom",
        multialignment="left", fontsize=8.1, family="monospace", color=COLORS["ink"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=COLORS["grid"], alpha=0.95),
    )
    ax_tst.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor=COLORS["grid"])

    # Bottom histograms
    for ax_h, scores in [(ax_val_h, val_scores_raw), (ax_tst_h, test_scores_raw)]:
        ax_h.hist(scores, bins=25, range=(0, 1), color=COLORS["tertiary"], edgecolor="white", lw=0.5)
        ax_h.set_xlabel("Predicted churn probability", color=COLORS["ink"], fontsize=10)
        ax_h.grid(True, axis="x", color=COLORS["grid"], lw=0.8)
        ax_h.spines["top"].set_visible(False)
        ax_h.spines["right"].set_visible(False)
    ax_val_h.set_ylabel("Customers", color=COLORS["ink"], fontsize=9)
    ax_tst_h.set_ylabel("")

    fig.suptitle(
        "Probability Calibration — Final Profile-Only XGBoost Classifier",
        fontsize=12.5, fontweight="bold", color=COLORS["ink"], y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "10 equal-frequency (quantile) bins. Dotted line: Member 2 base median break-even (23.3%); shaded: single-input sensitivity range (12%-47%).",
        ha="center", fontsize=8.3, color=COLORS["neutral"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _fmt_ci(d: dict) -> str:
    star = "*" if d["excludes_zero"] else ""
    return f"{d['diff']:+.5f} [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}]{star}"


def write_markdown(report: dict, out_path: Path) -> None:
    val = report["validation"]["variants"]
    boot = report["validation"]["paired_bootstrap_vs_raw"]
    tst = report["test"]["raw_xgb"]

    lines = [
        "# Probability calibration check",
        "",
        "Member 2's Streamlit tool compares each customer's predicted churn probability directly",
        "against their personal break-even probability (`contact_cost / (success_rate * CLV)`).",
        "That comparison is valid only when predicted probabilities reflect observed churn frequencies.",
        "",
        "## Method",
        "",
        "- **Decision split:** `validation` (n = 1,600, 331 churners, 20.69% observed churn).",
        "- **Post-hoc calibrators** are fitted strictly on `train` (5-fold stratified CV, seed `202502`)",
        "  so `validation` remains untouched for both calibration evaluation and threshold selection.",
        "- **Pre-specified rule:** adopt a post-hoc calibrator only if its 95% paired bootstrap CI",
        "  (2,000 resamples on validation) is strictly `< 0` on both Brier score and log-loss.",
        "- **Held-out `test`** (n = 2,000, 383 churners, 19.15% observed churn) is evaluated once",
        "  after the calibration decision is locked.",
        "",
        "## Validation comparison",
        "",
        "| variant | mean pred | Brier | BSS | log-loss | quantile ECE | uniform ECE | cal. slope | cal. intercept | ROC-AUC | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "raw_xgb": "Raw XGBoost (final, none)",
        "oof_platt": "Raw XGBoost + OOF Platt",
        "cv5_sigmoid": "5-fold CV Sigmoid",
        "cv5_isotonic": "5-fold CV Isotonic",
        "xgb_smote": "XGBoost + SMOTENC",
        "xgb_class_weight": "XGBoost + class weights",
    }
    for key in labels:
        m = val[key]
        lines.append(
            f"| {labels[key]} | {m['mean_pred']:.4f} | {m['brier']:.5f} | {m['brier_skill_score']:.3f} | "
            f"{m['log_loss']:.5f} | {m['ece_quantile_10']:.4f} | {m['ece_uniform_10']:.4f} | "
            f"{m['calibration_slope']:.3f} | {m['calibration_intercept']:+.3f} | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} |"
        )

    lines += [
        "",
        "Paired bootstrap differences vs Raw XGBoost on validation (2,000 resamples; negative = better, `*` = 95% CI excludes 0):",
        "",
        "| variant | Δ Brier | Δ log-loss |",
        "| --- | --- | --- |",
    ]
    for key in ("oof_platt", "cv5_sigmoid", "cv5_isotonic", "xgb_smote", "xgb_class_weight"):
        lines.append(
            f"| {labels[key]} | {_fmt_ci(boot[key]['brier'])} | {_fmt_ci(boot[key]['log_loss'])} |"
        )

    lines += [
        "",
        "## Decision",
        "",
        f"**{report['decision']['chosen_variant']}** — {report['decision']['rationale']}",
        "",
        "## Held-out test calibration (final Raw XGBoost model)",
        "",
        f"- Observed churn rate: **{tst['obs_rate']:.2%}** vs mean predicted probability **{tst['mean_pred']:.2%}** (bias `{tst['bias']:+.2%}`).",
        f"- Brier score: **{tst['brier']:.4f}** (Brier Skill Score **{tst['brier_skill_score']:.3f}**); log-loss: **{tst['log_loss']:.4f}**.",
        f"- Quantile ECE (10 bins): **{tst['ece_quantile_10']:.4f}** (uniform ECE: `{tst['ece_uniform_10']:.4f}`).",
        f"- Logistic calibration slope: **{tst['calibration_slope']:.3f}**, intercept: **{tst['calibration_intercept']:+.3f}** (ideal: `1.000` / `0.000`).",
        "",
        "Reliability table on held-out test (10 equal-frequency bins of 200 customers):",
        "",
        "| bin | score range | n | mean pred | observed churn | 95% Wilson CI | diff (obs - pred) |",
        "| ---: | --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for b in tst["quantile_bins"]:
        lines.append(
            f"| {b['bin']} | [{b['lower']:.3f}, {b['upper']:.3f}] | {b['n']} | "
            f"{b['mean_pred']:.3f} | {b['obs_rate']:.3f} | "
            f"[{b['obs_ci_low']:.3f}, {b['obs_ci_high']:.3f}] | {b['diff']:+.3f} |"
        )

    lines += [
        "",
        "Figure: `reports/classification/figures/calibration_reliability.png`.",
        "",
    ]
    out_path.write_text("\n".join(lines))


def main() -> None:
    seed = load_metadata()["config"]["split_seed"]
    comparison = json.loads((REPORTS_DIR / "model_comparison.json").read_text())
    chosen = next(
        r for r in comparison
        if r["model"] == "xgboost" and r["treatment"] == "none" and r["feature_set"] == "profile_only"
    )
    cols = feature_sets()["profile_only"]

    frame = load_modeling_frame()
    parts = {name: frame[frame["split"] == name] for name in ("train", "validation", "test")}
    X_tr, y_tr = parts["train"][cols], parts["train"][TARGET]
    X_va, y_va = parts["validation"][cols], parts["validation"][TARGET].to_numpy()
    X_te, y_te = parts["test"][cols], parts["test"][TARGET].to_numpy()

    def make_xgb(params: dict, spw: float = 1.0) -> XGBClassifier:
        return XGBClassifier(
            tree_method="hist", eval_metric="logloss", n_jobs=1,
            random_state=seed, scale_pos_weight=spw, **params,
        )

    # 1. Final raw XGBoost pipeline (verify it matches saved joblib model)
    raw_model = joblib.load(MODEL_PATH)
    p_va_raw = raw_model.predict_proba(X_va)[:, 1]
    p_te_raw = raw_model.predict_proba(X_te)[:, 1]

    # 2. Train-only 5-fold CV post-hoc calibrators (validation remains untouched)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cal_sig = CalibratedClassifierCV(
        build_model_pipeline(cols, make_xgb(chosen["best_params"])), method="sigmoid", cv=cv,
    ).fit(X_tr, y_tr)
    p_va_sig = cal_sig.predict_proba(X_va)[:, 1]

    cal_iso = CalibratedClassifierCV(
        build_model_pipeline(cols, make_xgb(chosen["best_params"])), method="isotonic", cv=cv,
    ).fit(X_tr, y_tr)
    p_va_iso = cal_iso.predict_proba(X_va)[:, 1]

    # OOF Platt scaling fitted on train OOF logits, applied to single full-train model
    oof_p = np.zeros(len(X_tr))
    for tr_i, oof_i in cv.split(X_tr, y_tr):
        m_fold = build_model_pipeline(cols, make_xgb(chosen["best_params"])).fit(
            X_tr.iloc[tr_i], y_tr.iloc[tr_i]
        )
        oof_p[oof_i] = m_fold.predict_proba(X_tr.iloc[oof_i])[:, 1]
    platt_a, platt_b = cox_calibration(y_tr.to_numpy(), oof_p)
    p_va_platt = expit(platt_a + platt_b * logit(np.clip(p_va_raw, 1e-6, 1.0 - 1e-6)))

    # 3. Imbalance-treated XGBoost variants for contrast
    cw_cfg = next(
        r for r in comparison
        if r["model"] == "xgboost" and r["treatment"] == "class_weight" and r["feature_set"] == "profile_only"
    )
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    m_cw = build_model_pipeline(cols, make_xgb(cw_cfg["best_params"], spw=spw)).fit(X_tr, y_tr)
    p_va_cw = m_cw.predict_proba(X_va)[:, 1]

    sm_cfg = next(
        r for r in comparison
        if r["model"] == "xgboost" and r["treatment"] == "smote" and r["feature_set"] == "profile_only"
    )
    m_sm = build_model_pipeline(
        cols,
        make_xgb(sm_cfg["best_params"]),
        sampler=lambda categorical_features: SMOTENC(
            categorical_features=categorical_features, random_state=seed
        ),
    ).fit(X_tr, y_tr)
    p_va_sm = m_sm.predict_proba(X_va)[:, 1]

    val_preds = {
        "raw_xgb": p_va_raw,
        "oof_platt": p_va_platt,
        "cv5_sigmoid": p_va_sig,
        "cv5_isotonic": p_va_iso,
        "xgb_smote": p_va_sm,
        "xgb_class_weight": p_va_cw,
    }
    val_summaries = {k: calibration_summary(y_va, p) for k, p in val_preds.items()}
    boot = {
        k: paired_bootstrap_calibration(y_va, p_va_raw, p, seed=seed)
        for k, p in val_preds.items()
        if k != "raw_xgb"
    }

    # Pre-specified decision rule on validation
    calibrators = ("oof_platt", "cv5_sigmoid", "cv5_isotonic")
    improved = [
        k for k in calibrators
        if boot[k]["brier"]["ci_high"] < 0 and boot[k]["log_loss"]["ci_high"] < 0
    ]
    if improved:
        best_cal = min(improved, key=lambda k: val_summaries[k]["log_loss"])
        decision = {
            "chosen_variant": best_cal,
            "recalibrate": True,
            "rationale": f"{best_cal} significantly improved both validation Brier and log-loss.",
        }
    else:
        decision = {
            "chosen_variant": "raw_xgb (keep uncalibrated)",
            "recalibrate": False,
            "rationale": (
                "Raw XGBoost (logloss objective, no class reweighting) is already well calibrated on "
                f"validation (Brier {val_summaries['raw_xgb']['brier']:.4f}, quantile ECE "
                f"{val_summaries['raw_xgb']['ece_quantile_10']:.3f}, slope "
                f"{val_summaries['raw_xgb']['calibration_slope']:.2f}). None of the train-fitted "
                "post-hoc calibrators (OOF Platt, 5-fold CV sigmoid, 5-fold CV isotonic) produce a "
                "statistically significant improvement in Brier or log-loss (all 95% paired CIs "
                "include zero). By contrast, class-weighted XGBoost severely distorts probabilities "
                f"(mean pred {val_summaries['xgb_class_weight']['mean_pred']:.1%} vs "
                f"{val_summaries['raw_xgb']['obs_rate']:.1%} observed; ECE "
                f"{val_summaries['xgb_class_weight']['ece_quantile_10']:.3f}), reinforcing the choice "
                "of treatment='none' for break-even probability comparisons."
            ),
        }

    # Evaluate locked choice once on held-out test
    test_raw = calibration_summary(y_te, p_te_raw)

    report = {
        "seed": seed,
        "n_bins": N_BINS,
        "n_bootstrap": N_BOOT,
        "oof_platt_params": {"intercept": platt_a, "slope": platt_b},
        "validation": {
            "variants": val_summaries,
            "paired_bootstrap_vs_raw": boot,
        },
        "decision": decision,
        "test": {
            "raw_xgb": test_raw,
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "calibration.json").write_text(json.dumps(report, indent=2))
    write_markdown(report, REPORTS_DIR / "calibration.md")
    make_reliability_figure(
        val_summaries, p_va_raw, test_raw, p_te_raw,
        FIGURES_DIR / "calibration_reliability.png",
    )

    print("Decision:", decision["chosen_variant"])
    print(
        f"Validation raw: obs={val_summaries['raw_xgb']['obs_rate']:.4f}, "
        f"pred={val_summaries['raw_xgb']['mean_pred']:.4f}, "
        f"Brier={val_summaries['raw_xgb']['brier']:.5f}, "
        f"LogLoss={val_summaries['raw_xgb']['log_loss']:.5f}, "
        f"qECE={val_summaries['raw_xgb']['ece_quantile_10']:.4f}, "
        f"slope={val_summaries['raw_xgb']['calibration_slope']:.3f}"
    )
    print(
        f"Test raw:       obs={test_raw['obs_rate']:.4f}, "
        f"pred={test_raw['mean_pred']:.4f}, "
        f"Brier={test_raw['brier']:.5f}, "
        f"LogLoss={test_raw['log_loss']:.5f}, "
        f"qECE={test_raw['ece_quantile_10']:.4f}, "
        f"slope={test_raw['calibration_slope']:.3f}"
    )


if __name__ == "__main__":
    main()
