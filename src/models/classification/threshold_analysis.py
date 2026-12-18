"""Business threshold selection and economic sensitivity analysis (Member 3 + Member 2 KPIs).

Uses Member 2's retention economics (src/analytics/config.py and src/analytics/kpi.py):
- CLV and contact cost are computed per customer from balance and products_number, using the
  training-set churn rate (0.2067) for the CLV retention factor so validation and test labels
  never leak into CLV.
- Operating thresholds are selected strictly on `validation` (n = 1,600) by maximizing net
  retention value over Member 2's 0.01 grid (`kpi.threshold_curve` + `kpi.optimal_threshold`).
- Sensitivity is analyzed across joint low/base/high cases and one-at-a-time shifts of all
  seven assumptions in `analytics.config.ASSUMPTIONS`, plus call-centre capacity caps.
- Locked policies are evaluated once on held-out `test` (n = 2,000), with paired bootstrap
  95% CIs (2,000 resamples) on net retention value.

Outputs:
  reports/classification/threshold_analysis.json
  reports/classification/threshold_analysis.md
  reports/classification/figures/threshold_economics.png
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analytics import kpi  # noqa: E402
from analytics.config import ASSUMPTIONS  # noqa: E402
from analytics.kpi import EconomicsParams  # noqa: E402
from baseline_logreg import evaluate  # noqa: E402
from common import REPO_ROOT, REPORTS_DIR, TARGET, feature_sets, load_metadata, load_modeling_frame  # noqa: E402
from thresholds import (  # noqa: E402
    build_risk_bands,
    business_optimal_threshold,
    business_threshold_curve,
    customer_economics,
    max_f1_threshold,
    personalized_outcome,
)

MODEL_PATH = REPO_ROOT / "models" / "classification" / "churn_model.joblib"
FIGURES_DIR = REPORTS_DIR / "figures"
N_BOOT = 2000

COLORS = {
    "primary": "#257de0",
    "secondary": "#e0245e",
    "tertiary": "#84b9f3",
    "neutral": "#666666",
    "ink": "#191919",
    "grid": "#e6e6e6",
}

ASSUMPTION_LABELS = {
    "offer_success_rate": "Offer success rate (15%-45%)",
    "offer_cost_share": "Offer cost share (10%-30%)",
    "horizon_years": "CLV horizon (3-7 yrs)",
    "discount_rate": "Discount rate (8%-12%)",
    "contact_cost": "Fixed contact cost (EUR 2-10)",
    "net_interest_margin": "Net interest margin (1%-3%)",
    "fee_per_product": "Fee per product (EUR 15-50)",
}


def per_customer_net_value(
    y: np.ndarray,
    flagged: np.ndarray,
    clv_eur: np.ndarray,
    cost_eur: np.ndarray,
    success_rate: float,
) -> np.ndarray:
    """Customer-level realized net value (EUR) under a contact mask, for paired bootstrap."""
    return np.where(flagged, np.where(y, success_rate * clv_eur, 0.0) - cost_eur, 0.0)


def paired_bootstrap_net_value(
    y: np.ndarray,
    flagged_a: np.ndarray,
    flagged_b: np.ndarray,
    clv_eur: np.ndarray,
    cost_eur: np.ndarray,
    success_rate: float,
    seed: int,
    n_boot: int = N_BOOT,
) -> dict:
    """Paired bootstrap 95% CI for net_value(A) - net_value(B) on the same resampled customers."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    nv_a = per_customer_net_value(y, flagged_a, clv_eur, cost_eur, success_rate)
    nv_b = per_customer_net_value(y, flagged_b, clv_eur, cost_eur, success_rate)
    diffs = (nv_a - nv_b)[idx].sum(axis=1)
    lo, hi = float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
    return {
        "diff_eur": float((nv_a - nv_b).sum()),
        "ci_low_eur": lo,
        "ci_high_eur": hi,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def make_threshold_figure(
    val_curve: pd.DataFrame,
    t_biz: float,
    t_f1: float,
    f1_val_outcome: dict,
    oat_rows: list[dict],
    out_path: Path,
) -> None:
    """2-panel figure: validation net-value/ROI curve (left) and assumption sensitivity tornado (right)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.4), dpi=180, facecolor="white",
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.62},
    )

    # Left panel: validation net value (kEUR) & ROI vs threshold
    sub = val_curve[val_curve["threshold"] <= 0.70]
    ax1.plot(sub["threshold"], sub["net_value_eur"] / 1000.0, color=COLORS["primary"], lw=2.2,
             label="Net retention value (kEUR)")
    ax1.set_xlabel("Operating probability threshold", color=COLORS["ink"], fontsize=10)
    ax1.set_ylabel("Validation net value (kEUR)", color=COLORS["primary"], fontsize=10)
    ax1.tick_params(axis="y", labelcolor=COLORS["primary"])
    ax1.grid(True, color=COLORS["grid"], lw=0.8)
    ax1.spines["top"].set_visible(False)

    # Mark business optimum and max-F1 placeholder (exact outcome at t_f1)
    biz_row = val_curve.loc[np.isclose(val_curve["threshold"], t_biz)].iloc[0]

    ax1.axvline(t_biz, color=COLORS["primary"], ls="--", lw=1.3, alpha=0.85)
    ax1.scatter([t_biz], [biz_row["net_value_eur"] / 1000.0], color=COLORS["primary"], s=55, zorder=5)
    ax1.annotate(
        f"Business t* = {t_biz:.2f}\nEUR {biz_row['net_value_eur']/1000:.1f}k ({biz_row['flagged_share']:.0%} flagged)",
        xy=(t_biz, biz_row["net_value_eur"] / 1000.0),
        xytext=(t_biz + 0.04, biz_row["net_value_eur"] / 1000.0 + 24),
        fontsize=8.3, color=COLORS["primary"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["primary"], lw=1.0),
    )

    f1_net_k = f1_val_outcome["net_value_eur"] / 1000.0
    ax1.axvline(t_f1, color=COLORS["secondary"], ls=":", lw=1.4, alpha=0.85)
    ax1.scatter([t_f1], [f1_net_k], color=COLORS["secondary"], s=48, zorder=5)
    ax1.annotate(
        f"Max-F1 = {t_f1:.3f}\nEUR {f1_net_k:.1f}k ({f1_val_outcome['flagged_share']:.0%} flagged)",
        xy=(t_f1, f1_net_k),
        xytext=(t_f1 - 0.16, f1_net_k - 72),
        fontsize=8.3, color=COLORS["secondary"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=COLORS["secondary"], lw=1.0),
    )

    # Secondary axis: ROI
    ax1_r = ax1.twinx()
    roi_sub = sub[sub["flagged"] > 0]
    ax1_r.plot(roi_sub["threshold"], roi_sub["roi"], color=COLORS["neutral"], lw=1.4, ls="-.",
               alpha=0.8, label="Campaign ROI (right axis)")
    ax1_r.set_ylabel("Campaign ROI (net / cost)", color=COLORS["neutral"], fontsize=9.5, labelpad=6)
    ax1_r.tick_params(axis="y", labelcolor=COLORS["neutral"])
    ax1_r.spines["top"].set_visible(False)

    ax1.set_ylim(0, max(sub["net_value_eur"]) / 1000.0 * 1.28)
    ax1.set_title("Validation net value & ROI (base assumptions)", fontsize=10.8, fontweight="bold",
                  color=COLORS["ink"], pad=10)

    # Right panel: one-at-a-time sensitivity tornado
    ordered = sorted(oat_rows, key=lambda r: abs(r["threshold_high"] - r["threshold_low"]))
    y_pos = np.arange(len(ordered))
    labels = [ASSUMPTION_LABELS[r["assumption"]] for r in ordered]
    for i, r in enumerate(ordered):
        lo_t, hi_t = r["threshold_low"], r["threshold_high"]
        ax2.barh(i, lo_t - t_biz, left=t_biz, height=0.55, color=COLORS["secondary"], alpha=0.85,
                 label="Input at low" if i == 0 else None)
        ax2.barh(i, hi_t - t_biz, left=t_biz, height=0.55, color=COLORS["primary"], alpha=0.85,
                 label="Input at high" if i == 0 else None)
        left_edge = min(lo_t, hi_t, t_biz)
        right_edge = max(lo_t, hi_t, t_biz)
        if right_edge - left_edge > 0.005:
            ax2.text(right_edge + 0.012, i, f"[{min(lo_t, hi_t):.2f}, {max(lo_t, hi_t):.2f}]",
                     va="center", fontsize=8.1, color=COLORS["ink"])
        else:
            ax2.text(t_biz + 0.012, i, f"{t_biz:.2f} (unchanged)", va="center", fontsize=8.1,
                     color=COLORS["neutral"])

    ax2.axvline(t_biz, color=COLORS["ink"], lw=1.2, ls="--")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.6, color=COLORS["ink"])
    ax2.set_xlim(0.0, 0.56)
    ax2.set_xlabel("Validation-optimal threshold t*", color=COLORS["ink"], fontsize=10)
    ax2.set_title("Threshold sensitivity (one input varied at a time)", fontsize=10.8,
                  fontweight="bold", color=COLORS["ink"], pad=10)
    ax2.grid(True, axis="x", color=COLORS["grid"], lw=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=COLORS["grid"])

    fig.suptitle(
        "Retention Economics & Business Threshold Selection (Member 2 KPIs + Final XGBoost)",
        fontsize=12.0, fontweight="bold", color=COLORS["ink"], y=0.99,
    )
    fig.text(
        0.5, 0.005,
        "Thresholds selected on validation (n = 1,600) using Member 2's kpi.threshold_curve (0.01 grid) and train churn rate (20.67%) in CLV.",
        ha="center", fontsize=8.2, color=COLORS["neutral"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def write_markdown(report: dict, out_path: Path) -> None:
    t_biz = report["base_selection"]["threshold"]
    t_f1 = report["max_f1_reference"]["threshold"]
    bands = report["base_selection"]["risk_bands"]

    lines = [
        "# Business threshold selection & sensitivity analysis",
        "",
        "Replaces the statistical max-F1 placeholder (`0.3662`) with the retention-economics",
        "operating threshold defined by Member 2 (`src/analytics/config.py`, `src/analytics/kpi.py`,",
        "`docs/business/kpi_definitions.md`).",
        "",
        "## Setup (zero leakage)",
        "",
        f"- **Model:** `churn-xgb-profile-v1` (raw XGBoost, verified calibrated in `calibration.md`).",
        f"- **CLV retention churn rate:** training-set churn rate (`{report['train_churn_rate']:.4%}`),",
        "  so validation and test labels never enter CLV. (Using overall Kaggle churn 20.37% gives the",
        "  exact same validation-optimal threshold `0.20` on the 0.01 grid.)",
        "- **Threshold selection:** `validation` split only (n = 1,600, 331 churners), maximizing",
        "  expected net retention value over Member 2's 0.01 probability grid (`kpi.threshold_curve`",
        "  and `kpi.optimal_threshold`).",
        "- **Held-out evaluation:** locked thresholds evaluated once on `test` (n = 2,000, 383 churners).",
        "",
        "## Base-case threshold & risk bands",
        "",
        f"- **Selected business threshold (base case):** **`{t_biz:.2f}`** (vs max-F1 placeholder `{t_f1:.4f}`).",
        f"- **Updated risk bands:** `low` `< {bands['low'][1]:.2f}` | `medium` `{bands['medium'][0]:.2f}–{bands['medium'][1]:.2f}` | `high` `>= {bands['high'][0]:.2f}` (flagged for retention action).",
        "  Because the business threshold (`0.20`) sits just below the training base rate (`0.207`),",
        "  the low/medium cut-off moves to half the threshold (`0.10`) so `medium` remains a meaningful",
        "  watchlist tier instead of collapsing.",
        "",
        "Test-set customer distribution across the updated risk bands (n = 2,000):",
        "",
        "| risk band | score range | test customers | share | observed churn | mean pred | mean CLV (EUR) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in report["test_risk_bands"]:
        lines.append(
            f"| {b['band']} | [{b['low']:.2f}, {b['high']:.2f}] | {b['n']:,} | {b['share']:.1%} | "
            f"{b['obs_churn_rate']:.1%} | {b['mean_pred']:.1%} | {b['mean_clv_eur']:,.0f} |"
        )

    lines += [
        "",
        "## Policy comparison on held-out test (base assumptions, n = 2,000)",
        "",
        "| policy | threshold | flagged | flagged % | precision | recall | F1 | cost (EUR) | saved CLV (EUR) | net value (EUR) | ROI |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in report["test_policies"]:
        t_str = p["threshold_label"]
        lines.append(
            f"| {p['policy']} | {t_str} | {p['flagged']:,} | {p['flagged_share']:.1%} | "
            f"{p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | "
            f"{p['cost_eur']:,.0f} | {p['saved_clv_eur']:,.0f} | {p['net_value_eur']:,.0f} | {p['roi']:.2f}x |"
        )

    b_f1 = report["test_bootstrap_diffs"]["business_vs_max_f1"]
    b_pers = report["test_bootstrap_diffs"]["personalized_vs_business"]
    lines += [
        "",
        "Paired bootstrap 95% CIs on held-out test net value (2,000 resamples, base assumptions):",
        "",
        f"- **Business global (`0.20`) vs Max-F1 (`0.3662`):** `{b_f1['diff_eur']:+,.0f} EUR` "
        f"`[{b_f1['ci_low_eur']:+,.0f}, {b_f1['ci_high_eur']:+,.0f}]` "
        f"({'excludes 0' if b_f1['excludes_zero'] else 'includes 0'}).",
        f"- **Per-customer break-even (`p >= break_even_i`) vs Business global (`0.20`):** "
        f"`{b_pers['diff_eur']:+,.0f} EUR` `[{b_pers['ci_low_eur']:+,.0f}, {b_pers['ci_high_eur']:+,.0f}]` "
        f"({'excludes 0' if b_pers['excludes_zero'] else 'includes 0'}).",
        "",
        "Key operational takeaway: on validation, the net-value curve is **very flat** across `0.18–0.36`",
        "(EUR 219k–228k, <4% variation), while campaign spend drops 35% and ROI climbs from `1.29x` to",
        "`1.91x`. On held-out test—where observed churn is 1.54 pp lower (`19.15%` vs `20.69%`) and",
        "customers in `[0.20, 0.35)` churn at `20.5%`, just below the `23.3%` break-even—the aggressive",
        "unconstrained `0.20` cut-off earns less net value (`EUR 227k`, ROI `1.00x`) than the 20%",
        "capacity-capped cut-off (`0.33`, `EUR 243k`, ROI `1.57x`) or max-F1 (`0.366`, `EUR 249k`,",
        "ROI `1.76x`). Meanwhile, applying Member 2's per-customer break-even filter (`p >= break_even_i`)",
        "skips zero-balance low-CLV accounts in the 20%–42% band, cutting spend by EUR 23k and lifting",
        "ROI to `1.13x`. This reinforces two operational recommendations: (1) use `0.20` as the base",
        "alert threshold from Member 2's economics while letting the Streamlit tool apply each customer's",
        "individual `worth_contacting` check, and (2) if call-centre capacity is limited (~20%), operate",
        "near the upper edge of the flat plateau (`0.33`) for higher ROI and downside protection.",
        "",
        "## Sensitivity analysis (thresholds selected on validation, evaluated on test)",
        "",
        "### Joint assumption scenarios (`low` / `base` / `high`)",
        "",
        "| case | val t* | val net (EUR) | test flagged % | test cost (EUR) | test net (EUR) | test ROI |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["joint_cases"]:
        lines.append(
            f"| {s['case']} | {s['val_threshold']:.2f} | {s['val_net_value_eur']:,.0f} | "
            f"{s['test']['flagged_share']:.1%} | {s['test']['cost_eur']:,.0f} | "
            f"{s['test']['net_value_eur']:,.0f} | {s['test']['roi']:.2f}x |"
        )

    lines += [
        "",
        "### One-at-a-time sensitivity (base = `0.20`)",
        "",
        "| assumption | low value -> val t* | high value -> val t* | test net at low t* (EUR) | test net at high t* (EUR) |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for r in report["one_at_a_time"]:
        lines.append(
            f"| {ASSUMPTION_LABELS[r['assumption']]} | {r['value_low']} → **{r['threshold_low']:.2f}** | "
            f"{r['value_high']} → **{r['threshold_high']:.2f}** | "
            f"{r['test_net_low_eur']:,.0f} | {r['test_net_high_eur']:,.0f} |"
        )

    lines += [
        "",
        "Consistent with Member 2's `kpi_definitions.md`, the optimal threshold is driven almost",
        "entirely by **offer success rate** (`0.09–0.41`) and **offer cost share** (`0.08–0.36`),",
        "and moderately by **CLV horizon** (`0.15–0.36`). Net interest margin, product fees, and",
        "fixed contact cost barely move `t*`. Before a live campaign, the bank should run a",
        "randomized control-group A/B test to measure true offer success rate and incentive cost.",
        "",
        "Figure: `reports/classification/figures/threshold_economics.png`.",
        "",
    ]
    out_path.write_text("\n".join(lines))


def main() -> None:
    seed = load_metadata()["config"]["split_seed"]
    cols = feature_sets()["profile_only"]
    frame = load_modeling_frame()
    parts = {name: frame[frame["split"] == name] for name in ("train", "validation", "test")}
    train_churn = float(parts["train"][TARGET].mean())

    model = joblib.load(MODEL_PATH)
    val_scores = model.predict_proba(parts["validation"][cols])[:, 1]
    test_scores = model.predict_proba(parts["test"][cols])[:, 1]
    val_y = parts["validation"][TARGET]
    test_y = parts["test"][TARGET]

    # Base-case economics
    base_params = EconomicsParams.from_case("base")
    val_econ = customer_economics(parts["validation"], train_churn, base_params)
    test_econ = customer_economics(parts["test"], train_churn, base_params)

    val_curve = business_threshold_curve(
        val_y, val_scores, val_econ["clv_eur"], val_econ["contact_cost_eur"], base_params
    )
    t_biz = business_optimal_threshold(val_curve)
    t_f1 = max_f1_threshold(val_y, val_scores)

    # Capacity-capped validation optimum (20% max contact share)
    val_curve_cap20 = business_threshold_curve(
        val_y, val_scores, val_econ["clv_eur"], val_econ["contact_cost_eur"], base_params,
        max_contact_share=0.20,
    )
    t_cap20 = business_optimal_threshold(val_curve_cap20)

    bands = build_risk_bands(t_biz, train_churn)

    # Risk-band breakdown on held-out test
    test_risk_bands = []
    for band_name, (lo, hi) in bands.items():
        if band_name == "high":
            mask = test_scores >= lo
        else:
            mask = (test_scores >= lo) & (test_scores < hi)
        test_risk_bands.append({
            "band": band_name,
            "low": lo,
            "high": hi,
            "n": int(mask.sum()),
            "share": float(mask.mean()),
            "obs_churn_rate": float(test_y.to_numpy()[mask].mean()) if mask.any() else 0.0,
            "mean_pred": float(test_scores[mask].mean()) if mask.any() else 0.0,
            "mean_clv_eur": float(test_econ["clv_eur"].to_numpy()[mask].mean()) if mask.any() else 0.0,
        })

    def eval_global_policy(name: str, threshold: float, label: str | None = None) -> dict:
        out = kpi.campaign_outcome(
            test_y, pd.Series(test_scores, index=test_y.index),
            test_econ["clv_eur"], test_econ["contact_cost_eur"], threshold, base_params,
        )
        cls = evaluate(test_y, test_scores, threshold)
        return {
            "policy": name,
            "threshold": float(threshold),
            "threshold_label": label or f"{threshold:.2f}",
            **out,
            "f1": cls["f1"],
        }

    pers_out = personalized_outcome(
        test_y, test_scores, test_econ["clv_eur"], test_econ["contact_cost_eur"],
        test_econ["break_even_prob"], base_params,
    )
    pers_prec, pers_rec = pers_out["precision"], pers_out["recall"]
    pers_f1 = 2 * pers_prec * pers_rec / (pers_prec + pers_rec) if (pers_prec + pers_rec) else 0.0

    test_policies = [
        eval_global_policy("Contact nobody", 1.01, "1.00"),
        eval_global_policy("Contact everyone", 0.00, "0.00"),
        eval_global_policy("Max-F1 placeholder (val)", t_f1, f"{t_f1:.4f}"),
        eval_global_policy("Business global (val, base)", t_biz, f"{t_biz:.2f}"),
        eval_global_policy("Business global, 20% capacity cap (val)", t_cap20, f"{t_cap20:.2f}"),
        {
            "policy": "Per-customer break-even (p >= break_even_i)",
            "threshold": None,
            "threshold_label": "per-customer",
            **pers_out,
            "f1": float(pers_f1),
        },
    ]

    # Paired bootstrap on held-out test net value
    y_te_b = test_y.to_numpy().astype(bool)
    clv_te = test_econ["clv_eur"].to_numpy()
    cost_te = test_econ["contact_cost_eur"].to_numpy()
    be_te = test_econ["break_even_prob"].to_numpy()
    test_bootstrap_diffs = {
        "business_vs_max_f1": paired_bootstrap_net_value(
            y_te_b, test_scores >= t_biz, test_scores >= t_f1,
            clv_te, cost_te, base_params.offer_success_rate, seed=seed,
        ),
        "personalized_vs_business": paired_bootstrap_net_value(
            y_te_b, test_scores >= be_te, test_scores >= t_biz,
            clv_te, cost_te, base_params.offer_success_rate, seed=seed,
        ),
    }

    # Joint low / base / high scenarios
    joint_cases = []
    for case in ("low", "base", "high"):
        p_c = EconomicsParams.from_case(case)
        ve_c = customer_economics(parts["validation"], train_churn, p_c)
        te_c = customer_economics(parts["test"], train_churn, p_c)
        vc_c = business_threshold_curve(val_y, val_scores, ve_c["clv_eur"], ve_c["contact_cost_eur"], p_c)
        t_c = business_optimal_threshold(vc_c)
        val_best = vc_c.loc[np.isclose(vc_c["threshold"], t_c)].iloc[0]
        test_out = kpi.campaign_outcome(
            test_y, pd.Series(test_scores, index=test_y.index),
            te_c["clv_eur"], te_c["contact_cost_eur"], t_c, p_c,
        )
        joint_cases.append({
            "case": case,
            "val_threshold": t_c,
            "val_net_value_eur": float(val_best["net_value_eur"]),
            "val_flagged_share": float(val_best["flagged_share"]),
            "test": test_out,
        })

    # One-at-a-time sensitivity on validation optimal threshold
    oat_rows = []
    for name, assumption in ASSUMPTIONS.items():
        row = {"assumption": name, "value_low": assumption.low, "value_base": assumption.base, "value_high": assumption.high}
        for side, val_num in (("low", assumption.low), ("high", assumption.high)):
            p_s = replace(base_params, **{name: val_num})
            ve_s = customer_economics(parts["validation"], train_churn, p_s)
            te_s = customer_economics(parts["test"], train_churn, p_s)
            vc_s = business_threshold_curve(val_y, val_scores, ve_s["clv_eur"], ve_s["contact_cost_eur"], p_s)
            t_s = business_optimal_threshold(vc_s)
            test_s = kpi.campaign_outcome(
                test_y, pd.Series(test_scores, index=test_y.index),
                te_s["clv_eur"], te_s["contact_cost_eur"], t_s, p_s,
            )
            row[f"threshold_{side}"] = t_s
            row[f"test_net_{side}_eur"] = float(test_s["net_value_eur"])
            row[f"test_flagged_share_{side}"] = float(test_s["flagged_share"])
        oat_rows.append(row)

    report = {
        "seed": seed,
        "train_churn_rate": train_churn,
        "base_assumptions": base_params.__dict__,
        "base_selection": {
            "threshold": t_biz,
            "risk_bands": bands,
            "validation_outcome": kpi.campaign_outcome(
                val_y, pd.Series(val_scores, index=val_y.index),
                val_econ["clv_eur"], val_econ["contact_cost_eur"], t_biz, base_params,
            ),
        },
        "max_f1_reference": {
            "threshold": t_f1,
            "validation_outcome": kpi.campaign_outcome(
                val_y, pd.Series(val_scores, index=val_y.index),
                val_econ["clv_eur"], val_econ["contact_cost_eur"], t_f1, base_params,
            ),
        },
        "test_risk_bands": test_risk_bands,
        "test_policies": test_policies,
        "test_bootstrap_diffs": test_bootstrap_diffs,
        "joint_cases": joint_cases,
        "one_at_a_time": oat_rows,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "threshold_analysis.json").write_text(json.dumps(report, indent=2))
    write_markdown(report, REPORTS_DIR / "threshold_analysis.md")
    make_threshold_figure(
        val_curve, t_biz, t_f1, report["max_f1_reference"]["validation_outcome"],
        oat_rows, FIGURES_DIR / "threshold_economics.png",
    )

    print(f"Base business threshold (validation): {t_biz:.2f} (risk bands: {bands})")
    for p in test_policies:
        print(
            f"  {p['policy']:44s} | t={p['threshold_label']:12s} | "
            f"flag={p['flagged_share']:.1%} | net=EUR {p['net_value_eur']:9,.0f} | ROI={p['roi']:.2f}x"
        )


if __name__ == "__main__":
    main()
