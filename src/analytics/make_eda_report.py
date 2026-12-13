"""Regenerate every EDA table, figure and the findings document.

    python src/analytics/make_eda_report.py [--run-dir data/generate/run-...]

Outputs (all under reports/eda/): figures/*.png, tables/*.csv, eda_findings.md.
Every number in eda_findings.md is computed here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analytics import eda_plots as plots  # noqa: E402
from analytics import eda_stats as stats  # noqa: E402
from analytics import (
    kpi,  # noqa: E402
    m1_reconciliation,  # noqa: E402
)
from analytics.config import EDA_DIR, FIGURES_DIR, OBSERVED, SIMULATED, TABLES_DIR  # noqa: E402
from analytics.data_loading import SIMULATED_FEATURES, customer_frame, load_generated, load_raw  # noqa: E402

PROFILE_NUMERIC = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "products_number",
    "estimated_salary",
]
PROFILE_FLAGS = ["credit_card", "active_member"]


def build_frame(raw: pd.DataFrame, generated: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Customer-level frame: profile, churn, simulated features, RFM scores."""
    frame = customer_frame(raw, generated["customer_features"])
    return frame.merge(
        stats.rfm_scores(generated["customer_features"]), on="customer_id", validate="one_to_one"
    )


def profile_groups(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Grouping of customers along each observed Kaggle dimension."""
    return {
        "Age band": stats.age_band(frame["age"]),
        "Number of products": frame["products_number"],
        "Balance band": pd.Series(stats.balance_band(frame["balance"]), index=frame.index),
        "Country": frame["country"],
        "Gender": frame["gender"],
        "Membership": frame["active_member"].map({0: "Inactive", 1: "Active"}),
        "Tenure (years)": frame["tenure"],
        "Credit score band": stats.credit_band(frame["credit_score"]),
        "Credit card": frame["credit_card"].map({0: "No card", 1: "Has card"}),
    }


def behaviour_groups(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Grouping of customers along each simulated behaviour dimension."""
    complaints = frame["complaints_3m"].clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
    return {
        "Transactions, last 90 days (quartile)": stats.quantile_band(frame["frequency_90d"]),
        "App logins, last 3 months (quartile)": stats.quantile_band(frame["logins_3m"]),
        "Transaction trend (3m vs previous 3m)": stats.trend_band(frame["txn_delta_3m"]),
        "Login trend (3m vs previous 3m)": stats.trend_band(frame["login_delta_3m"]),
        "Complaints, last 3 months": complaints,
        "Mobile share of transactions (quartile)": stats.quantile_band(frame["mobile_share_90d"]),
    }


def _tables(groups: dict[str, pd.Series], churn: pd.Series) -> dict[str, pd.DataFrame]:
    return {name: stats.churn_by_group(values, churn) for name, values in groups.items()}


def profile_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Churn-rate tables for the observed Kaggle dimensions."""
    return _tables(profile_groups(frame), frame["churn"])


def behaviour_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Churn-rate tables for simulated behaviour features (label is observed)."""
    return _tables(behaviour_groups(frame), frame["churn"])


def interaction_crosstabs(frame: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame]]:
    """Pairs of dimensions chosen to separate effects that overlap in the one-way charts."""
    g, churn = profile_groups(frame), frame["churn"]
    products = frame["products_number"].map(lambda k: "3-4" if k >= 3 else str(k))
    has_balance = frame["balance"].map(lambda b: "Has balance" if b > 0 else "Zero balance")
    return {
        "Age band x products": stats.churn_crosstab(g["Age band"], products, churn),
        "Country x membership": stats.churn_crosstab(g["Country"], g["Membership"], churn),
        "Country x balance": stats.churn_crosstab(g["Country"], has_balance, churn),
    }


def run_chi_square(frame: pd.DataFrame) -> pd.DataFrame:
    groups = {**profile_groups(frame), **behaviour_groups(frame)}
    source = {
        **dict.fromkeys(profile_groups(frame), "Observed"),
        **dict.fromkeys(behaviour_groups(frame), "Simulated"),
    }
    return stats.chi_square_tests(groups, frame["churn"], source)


def save_figure(fig, name: str) -> None:
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)


def save_tables(tables: dict[str, pd.DataFrame], prefix: str) -> None:
    for name, table in tables.items():
        slug = name.lower().split(" (")[0].replace(",", "").replace(" ", "_")
        table.to_csv(TABLES_DIR / f"{prefix}_{slug}.csv", index=False)


def fmt(table: pd.DataFrame, group: str) -> pd.Series:
    return table.set_index("group").loc[group]


def row_text(table: pd.DataFrame, group) -> str:
    r = fmt(table, group)
    return f"{r.churn_rate:.2%} ({int(r.churned):,}/{int(r.n):,})"


def interaction_lines(crosstabs, tests) -> list[str]:
    """Findings 11-13: combined risk factors and statistical tests, all computed."""
    ap = crosstabs["Age band x products"]
    (band, prod), top = ap["rate"].stack().idxmax(), ap["rate"].stack().max()
    top_n = int(ap["n"].loc[band, prod])

    cb = crosstabs["Country x balance"]
    de_n = int(cb["n"].loc["Germany", "Has balance"])
    de_rate = cb["rate"].loc["Germany", "Has balance"]
    rest = cb["n"].drop("Germany")["Has balance"].sum()
    rest_n = int(rest)
    rest_rate = cb["churned"].drop("Germany")["Has balance"].sum() / rest
    zero_de = int(cb["n"].loc["Germany", "Zero balance"])
    zero_rest = int(cb["n"].drop("Germany")["Zero balance"].sum())
    zero_text = "absent from Germany" if zero_de == 0 else f"n={zero_de} in Germany"

    obs = tests[tests["source"] == "Observed"]
    sim = tests[tests["source"] == "Simulated"]
    sig_obs = obs[obs["significant"]]
    strongest = ", ".join(
        f"{r.dimension} (V={r.cramers_v:.2f})" for r in sig_obs.head(3).itertuples()
    )
    weak = obs[~obs["significant"]]["dimension"].tolist()
    return [
        f"11. **Risk factors combine.** The highest churn rate among age band x product cells with "
        f"at least 50 customers is **{top:.1%}** for ages {band} with {prod} product(s) "
        f"(n={top_n:,}, a small group); see `14_churn_interactions.png`.",
        f"12. **The Germany effect is not explained by balances.** Among customers with a balance, "
        f"Germany churns at {de_rate:.1%} (n={de_n:,}) vs {rest_rate:.1%} elsewhere (n={rest_n:,}). "
        f"Zero-balance customers are {zero_text} ({zero_rest:,} elsewhere), so the comparison can "
        "only be made among customers with a balance.",
        f"13. **Chi-square tests (Holm-adjusted, alpha = 0.05).** {len(sig_obs)} of {len(obs)} "
        f"observed dimensions are significantly associated with churn; the strongest are "
        f"{strongest}. "
        + (f"Not significant: {', '.join(weak)}. " if weak else "")
        + f"Among {len(sim)} simulated behaviour groupings, {int(sim['significant'].sum())} are "
        "significant. Cramér's V shows the effect size; with 10,000 customers even a small effect "
        "can be significant (`15_chi_square_effects.png`).",
    ]


def findings_markdown(
    frame,
    generated,
    tables,
    behaviour,
    rfm_table,
    corr_obs,
    corr_sim,
    outliers,
    clv_info,
    crosstabs,
    tests,
    reconciliation,
):
    overall = frame["churn"].mean()
    products, country = tables["Number of products"], tables["Country"]
    age, bal, member = tables["Age band"], tables["Balance band"], tables["Membership"]
    peak_age = age.loc[age["churn_rate"].idxmax()]
    one = products.set_index("group").loc[1]
    all_groups = pd.concat(behaviour.values())
    large, small = all_groups[~all_groups["small_group"]], all_groups[all_groups["small_group"]]
    spread_rfm = rfm_table["churn_rate"].max() - rfm_table["churn_rate"].min()
    max_sim = corr_sim.iloc[:, 0].abs().max()
    top_obs = corr_obs.index[0]
    lines = [
        "# EDA findings (Member 2)",
        "",
        "Generated by `src/analytics/make_eda_report.py`. Every number below is computed from the data.",
        f"Groups are labelled **{OBSERVED}** (Kaggle columns and churn label) or **{SIMULATED}** "
        "(generated behaviour). All comparisons are unadjusted and descriptive, not causal.",
        "",
        "## Data used",
        "",
        f"- {len(frame):,} customers; overall churn rate **{overall:.2%}** "
        f"({int(frame['churn'].sum()):,}/{len(frame):,}).",
        f"- Generated tables: {len(generated['transactions']):,} transactions, "
        f"{len(generated['customer_monthly_activity']):,} customer-months, "
        f"{len(generated['customer_features']):,} feature rows, {len(generated['monitoring_batches']):,} monitoring rows.",
        "",
        "## Observed profile insights (Kaggle)",
        "",
        f"1. **Product count is non-linear.** Two products: {row_text(products, 2)}; one product: "
        f"{row_text(products, 1)} and {one.share_of_all_churn:.1%} of all churners; "
        f"three: {row_text(products, 3)}; four: {row_text(products, 4)}. The three- and four-product groups are small; "
        "treat their extreme rates with caution (see CI in the figure).",
        f"2. **Germany churns about twice as often.** Germany {row_text(country, 'Germany')}, "
        f"France {row_text(country, 'France')}, Spain {row_text(country, 'Spain')}.",
        f"3. **Age matters most.** Churn peaks at ages {peak_age.group}: {peak_age.churn_rate:.1%} "
        f"(n={int(peak_age.n):,}); under 30 it is {fmt(age, '<30').churn_rate:.1%}. "
        f"Age has the strongest linear correlation with churn (r = {corr_obs.loc[top_obs, 'pearson']:+.3f}, `{top_obs}`).",
        f"4. **Inactive members churn more.** Inactive {row_text(member, 'Inactive')} vs active {row_text(member, 'Active')}.",
        f"5. **Balance is not monotonic.** Zero balance: {row_text(bal, 'Zero')}; Q1 to Q4 of non-zero balances: "
        + ", ".join(f"{row_text(bal, q)}" for q in ("Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"))
        + ".",
        f"6. **Quality of the profile data.** No impossible values: ages {int(frame.age.min())}-{int(frame.age.max())}, "
        f"credit scores {int(frame.credit_score.min())}-{int(frame.credit_score.max())}, no negative balances. "
        f"IQR outliers: {int(outliers.set_index('column').loc['age', 'outliers']):,} for age, "
        f"{int(outliers.set_index('column').loc['credit_score', 'outliers']):,} for credit score, "
        f"{int(outliers.set_index('column').loc['balance', 'outliers']):,} for balance. They are plausible, so they are kept.",
        "",
        "## Simulated behaviour insights",
        "",
        f"7. **Behaviour is unrelated to churn, by construction.** The generator never used the churn label. "
        f"No simulated feature has |Spearman ρ| above {max_sim:.3f} with churn, and RFM segment churn rates span "
        f"only {spread_rfm * 100:.1f} percentage points. A model gain from these features should not be expected; "
        "this is a property of the synthetic data, not evidence about real customers.",
        "8. **The only link between simulated activity and the Kaggle profile is the active-member flag.** "
        "Active members transact and log in more because the generator scaled their rate by 1.15 and 0.85.",
        f"9. **Channel mix follows the scenario rules.** Mobile share of all transactions: "
        f"{(generated['transactions']['channel'] == 'mobile').mean():.1%}.",
        f"10. **Churn by behaviour group** is flat around the overall rate: groups of at least "
        f"{stats.SMALL_GROUP} customers range from {large['churn_rate'].min():.1%} to "
        f"{large['churn_rate'].max():.1%} ({len(small)} smaller group(s) excluded; see "
        "`behaviour_vs_churn.png`).",
        "",
        "## Interactions and statistical tests",
        "",
        *interaction_lines(crosstabs, tests),
        "",
        "## Business value (estimated)",
        "",
        f"14. **Estimated CLV** (base assumptions): mean EUR {clv_info['mean']:,.0f}, median EUR {clv_info['median']:,.0f}. "
        f"A customer is worth contacting when churn probability exceeds the break-even level, median "
        f"{clv_info['be_median']:.1%} under base assumptions (range {clv_info['be_low']:.1%}-{clv_info['be_high']:.1%} "
        "across low/high assumption sets). These are assumptions, see `docs/business/kpi_definitions.md`.",
        "",
        "## Implications for retention",
        "",
        "- Prioritise customers with one product, in Germany, aged 40-59, and inactive members; these are the groups with the "
        "highest observed churn and the largest share of churners.",
        "- Use behaviour features for **segmentation and personas**, not as evidence of churn drivers.",
        "- Re-evaluate the behavioural findings when real transaction data are available.",
        "",
        "## Limits",
        "",
        "- The Kaggle label's observation date and horizon are unconfirmed; the next-quarter interpretation is a project objective.",
        "- Simulated fields reflect documented scenario assumptions (`docs/generate_data_plan/generate_plan.md`).",
        "- Gender and country appear in the churn splits for description only. They should not decide who "
        "receives a retention offer without a fairness review.",
        "- EDA uses all 10,000 customers for description. Model and threshold selection must use the agreed train/validation split.",
        "",
        "## Cross-check with Member 1",
        "",
        f"{int(reconciliation['match'].sum())} of {len(reconciliation)} figures published by Member 1 "
        "(`docs/eda/eda_raw_insights.txt`, `docs/eda/eda_generated_insights.txt`) were recomputed "
        "with this package's code. "
        + (
            "All of them agree to the precision Member 1 reported."
            if reconciliation["match"].all()
            else "Differences: "
            + "; ".join(reconciliation.loc[~reconciliation["match"], "claim"])
            + "."
        ),
        "The full comparison is in `reports/eda/tables/m1_reconciliation.csv`.",
        "Member 1 covers data quality and first exploration; this package adds confidence intervals, "
        "small-group flags, interactions, significance tests, RFM segments and the business KPIs.",
        "",
        "## Figures",
        "",
    ]
    lines += [f"- `figures/{p.name}`" for p in sorted(FIGURES_DIR.glob("*.png"))]
    return "\n".join(lines) + "\n"


def main(run_dir: Path | None = None) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    generated = load_generated(run_dir)
    frame = build_frame(raw, generated)
    overall, n = frame["churn"].mean(), len(frame)

    # observed
    outliers = stats.iqr_outliers(frame, ["age", "credit_score", "balance", "estimated_salary"])
    outliers.to_csv(TABLES_DIR / "outliers_iqr.csv", index=False)
    corr_cols = [*PROFILE_NUMERIC, *PROFILE_FLAGS, "churn"]
    corr_matrix = frame[corr_cols].corr()
    corr_matrix.to_csv(TABLES_DIR / "correlation_observed.csv")
    corr_obs = stats.correlation_with_target(frame, [c for c in corr_cols if c != "churn"])
    tables = profile_tables(frame)
    save_tables(tables, "churn_by")

    save_figure(plots.numeric_distributions(raw), "01_numeric_distributions")
    save_figure(plots.outlier_boxplots(frame, outliers), "02_outliers_boxplots")
    save_figure(
        plots.correlation_heatmap(
            corr_matrix,
            n,
            OBSERVED,
            "Correlation matrix of profile variables and churn (Pearson)",
        ),
        "03_correlation_observed",
    )
    core = {k: tables[k] for k in ("Age band", "Number of products", "Balance band", "Country")}
    other = {k: tables[k] for k in ("Gender", "Membership", "Tenure (years)", "Credit score band")}
    save_figure(
        plots.churn_panel(
            core, overall, n, "Churn rate by age band, number of products, balance band and country"
        ),
        "04_churn_core_segments",
    )
    save_figure(
        plots.churn_panel(
            other,
            overall,
            n,
            "Churn rate by gender, membership, tenure and credit score band",
        ),
        "05_churn_other_segments",
    )

    # interactions and significance tests
    crosstabs = interaction_crosstabs(frame)
    for name, ct in crosstabs.items():
        slug = name.lower().replace(" x ", "_by_")
        ct["rate"].round(4).to_csv(TABLES_DIR / f"interaction_{slug}_rate.csv")
        ct["n"].to_csv(TABLES_DIR / f"interaction_{slug}_n.csv")
    tests = run_chi_square(frame)
    tests.to_csv(TABLES_DIR / "chi_square_tests.csv", index=False)
    save_figure(plots.interaction_heatmaps(crosstabs, overall, n), "14_churn_interactions")
    save_figure(plots.chi_square_effects(tests, n), "15_chi_square_effects")

    # simulated behaviour x observed label
    features = generated["customer_features"]
    rfm_table = stats.churn_by_group(frame["segment"], frame["churn"])
    rfm_table.to_csv(TABLES_DIR / "churn_by_rfm_segment.csv", index=False)
    behaviour = behaviour_tables(frame)
    save_tables(behaviour, "churn_by_behaviour")
    sim_corr = stats.correlation_with_target(frame, list(SIMULATED_FEATURES), method="spearman")
    sim_corr.to_csv(TABLES_DIR / "correlation_simulated_vs_churn.csv")

    save_figure(plots.rfm_distributions(features), "06_rfm_distributions")
    save_figure(plots.rfm_segments(rfm_table, overall, n), "07_rfm_segments_churn")
    save_figure(plots.behaviour_correlation(sim_corr, n), "08_behaviour_correlation")
    save_figure(
        plots.churn_panel_mixed(
            behaviour, overall, n, "Churn rate by simulated behaviour group", ncols=3
        ),
        "09_behaviour_vs_churn",
    )
    save_figure(plots.channel_mix(generated["transactions"]), "10_channel_mix")
    save_figure(
        plots.monthly_trends(generated["transactions"], generated["customer_monthly_activity"]),
        "11_monthly_trends",
    )
    save_figure(
        plots.activity_by_membership(frame, generated["customer_monthly_activity"]),
        "12_activity_by_membership",
    )

    # estimated value
    c = kpi.churn_rate(frame["churn"])
    p = kpi.EconomicsParams.from_case("base")
    margin = kpi.annual_margin(frame["balance"], frame["products_number"], p)
    value = kpi.clv(margin, c, p)
    be = kpi.break_even_probability(value, kpi.contact_cost_eur(margin, p), p)
    sens = kpi.sensitivity(frame, c)
    sens.to_csv(TABLES_DIR / "clv_sensitivity.csv", index=False)
    save_figure(plots.clv_distribution(value, n), "13_clv_distribution")
    sens_i = sens.set_index("case")
    clv_info = {
        "mean": value.mean(),
        "median": value.median(),
        "be_median": be.median(),
        "be_low": sens_i.loc["high", "median_break_even_prob"],
        "be_high": sens_i.loc["low", "median_break_even_prob"],
    }

    reconciliation = m1_reconciliation.reconcile(raw, generated)
    reconciliation.to_csv(TABLES_DIR / "m1_reconciliation.csv", index=False)

    (EDA_DIR / "eda_findings.md").write_text(
        findings_markdown(
            frame,
            generated,
            tables,
            behaviour,
            rfm_table,
            corr_obs,
            sim_corr,
            outliers,
            clv_info,
            crosstabs,
            tests,
            reconciliation,
        )
    )
    print(
        f"Wrote {len(list(FIGURES_DIR.glob('*.png')))} figures, tables and eda_findings.md to {EDA_DIR}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run-dir", type=Path, default=None, help="generated run folder (default: latest)"
    )
    main(parser.parse_args().run_dir)
