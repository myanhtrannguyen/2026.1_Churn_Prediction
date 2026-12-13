"""Every figure must carry a provenance tag and a row count (requirement R7)."""

import matplotlib.pyplot as plt
import pytest

from analytics import eda_plots as plots
from analytics import eda_stats as stats
from analytics.config import OBSERVED, SIMULATED
from analytics.data_loading import load_generated, load_raw
from analytics.make_eda_report import behaviour_tables, build_frame, profile_tables


@pytest.fixture(scope="module")
def data():
    raw, generated = load_raw(), load_generated()
    return raw, generated, build_frame(raw, generated)


def _check(fig, tag_part):
    """Provenance (data origin and row count) must be on the figure; no footer text remains."""
    info = getattr(fig, plots.FOOTER_ATTR)
    assert tag_part in info["tag"] and info["n"] > 0
    texts = [t.get_text() for t in fig.texts]
    assert info["subtitle"] in texts and f"{info['n']:,}" in info["subtitle"]
    assert info["title"] in texts
    assert not any(t.startswith("Source:") for t in texts)
    # descriptive titles: no verdict language
    assert not any(w in info["title"].lower() for w in ("barely", "unrelated", "peaks", "flat"))
    plt.close(fig)


def test_observed_figures_are_tagged(data):
    raw, _, frame = data
    overall = frame["churn"].mean()
    outliers = stats.iqr_outliers(frame, ["age", "credit_score", "balance", "estimated_salary"])
    _check(plots.numeric_distributions(raw), OBSERVED)
    _check(plots.outlier_boxplots(frame, outliers), OBSERVED)
    _check(plots.churn_panel(profile_tables(frame), overall, len(frame), "t"), OBSERVED)
    corr = frame[["age", "balance", "churn"]].corr()
    _check(plots.correlation_heatmap(corr, len(frame), OBSERVED, "t"), OBSERVED)


def test_simulated_figures_are_tagged(data):
    _, generated, frame = data
    overall = frame["churn"].mean()
    features = generated["customer_features"]
    _check(plots.rfm_distributions(features), SIMULATED)
    _check(plots.channel_mix(generated["transactions"]), SIMULATED)
    _check(
        plots.monthly_trends(generated["transactions"], generated["customer_monthly_activity"]),
        SIMULATED,
    )
    _check(plots.activity_by_membership(frame, generated["customer_monthly_activity"]), SIMULATED)
    rfm = stats.churn_by_group(frame["segment"], frame["churn"])
    _check(plots.rfm_segments(rfm, overall, len(frame)), SIMULATED)
    _check(plots.churn_panel_mixed(behaviour_tables(frame), overall, len(frame), "t", 3), SIMULATED)


def test_profile_tables_reproduce_documented_eda_numbers(data):
    _, _, frame = data
    t = profile_tables(frame)
    products = t["Number of products"].set_index("group")
    assert products.loc[2, "churned"] == 348 and products.loc[2, "n"] == 4590
    assert products.loc[1, "share_of_all_churn"] == pytest.approx(0.6917, abs=1e-4)
    country = t["Country"].set_index("group")
    assert country.loc["Germany", "churn_rate"] == pytest.approx(0.3244, abs=1e-4)
    assert t["Membership"].set_index("group").loc["Inactive", "churned"] == 1302
    assert not t["Number of products"].set_index("group").loc[2, "small_group"]
    assert t["Number of products"].set_index("group").loc[4, "small_group"]


def test_every_table_partitions_all_customers(data):
    _, _, frame = data
    for table in (*profile_tables(frame).values(), *behaviour_tables(frame).values()):
        assert table["n"].sum() == len(frame)
        assert table["churned"].sum() == frame["churn"].sum()


def test_interaction_and_chi_square_figures_are_tagged(data):
    from analytics.make_eda_report import interaction_crosstabs, run_chi_square

    _, _, frame = data
    overall = frame["churn"].mean()
    _check(plots.interaction_heatmaps(interaction_crosstabs(frame), overall, len(frame)), OBSERVED)
    _check(plots.chi_square_effects(run_chi_square(frame), len(frame)), SIMULATED)


def test_every_crosstab_cell_partition_covers_all_customers(data):
    from analytics.make_eda_report import interaction_crosstabs

    _, _, frame = data
    for name, ct in interaction_crosstabs(frame).items():
        assert ct["n"].to_numpy().sum() == len(frame), name
        assert ct["churned"].to_numpy().sum() == frame["churn"].sum(), name


def test_chi_square_reproduces_known_results(data):
    from analytics.make_eda_report import run_chi_square

    _, _, frame = data
    tests = run_chi_square(frame).set_index("dimension")
    assert tests.loc["Number of products", "chi2"] == pytest.approx(1503.63, abs=0.01)
    assert tests.loc["Number of products", "dof"] == 3
    assert bool(tests.loc["Age band", "significant"]) and bool(tests.loc["Country", "significant"])
    assert not bool(tests.loc["Credit card", "significant"])
    simulated = tests[tests["source"] == "Simulated"]
    assert not simulated["significant"].any()  # generator never used the label
    assert (tests["min_expected"] > 5).all()  # chi-square assumption holds for every test


def test_germany_has_no_zero_balance_customers(data):
    """Finding 12 relies on this: the Germany comparison is only possible with a balance."""
    from analytics.make_eda_report import interaction_crosstabs

    _, _, frame = data
    cb = interaction_crosstabs(frame)["Country x balance"]
    assert cb["n"].loc["Germany", "Zero balance"] == 0
    assert frame.loc[frame["country"] == "Germany", "balance"].min() > 0


def test_findings_document_has_interaction_section_without_nan(data):
    from analytics.config import EDA_DIR

    text = (EDA_DIR / "eda_findings.md").read_text()
    assert "## Interactions and statistical tests" in text and "Chi-square" in text
    assert "nan" not in text.lower().replace("financial", "")
