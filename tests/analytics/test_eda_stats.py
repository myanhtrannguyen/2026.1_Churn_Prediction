import numpy as np
import pandas as pd
import pytest

from analytics import eda_stats as s


def test_wilson_interval_known_values():
    low, high = s.wilson_interval(50, 100)
    assert (low, high) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    assert s.wilson_interval(0, 60)[0] == 0 and s.wilson_interval(0, 60)[1] > 0
    assert s.wilson_interval(60, 60)[1] == pytest.approx(1) and s.wilson_interval(60, 60)[0] < 1
    assert np.isnan(s.wilson_interval(0, 0)[0])


def test_churn_by_group_counts_and_flags():
    groups = pd.Series(["a"] * 4 + ["b"] * 2)
    churn = pd.Series([1, 0, 0, 0, 1, 1])
    t = s.churn_by_group(groups, churn).set_index("group")
    assert t.loc["a", "n"] == 4 and t.loc["a", "churn_rate"] == 0.25
    assert t.loc["b", "churn_rate"] == 1.0
    assert t["share_of_all_churn"].sum() == pytest.approx(1.0)
    assert t["small_group"].all()


def test_churn_by_group_keeps_categorical_order():
    groups = pd.Categorical(["hi", "lo", "lo"], categories=["lo", "hi"], ordered=True)
    t = s.churn_by_group(pd.Series(groups), pd.Series([1, 0, 1]))
    assert t["group"].tolist() == ["lo", "hi"]


def test_age_and_credit_bands_edges():
    assert s.age_band(pd.Series([18, 29, 30, 59, 60, 92])).tolist() == [
        "<30",
        "<30",
        "30-39",
        "50-59",
        "60+",
        "60+",
    ]
    assert s.credit_band(pd.Series([350, 599, 600, 850])).tolist() == [
        "<500",
        "500-599",
        "600-699",
        "800+",
    ]


def test_balance_band_separates_zero_and_uses_quartiles():
    balance = pd.Series([0, 0, 10, 20, 30, 40, 50, 60, 70, 80])
    bands = pd.Series(s.balance_band(balance))
    assert (bands == "Zero").sum() == 2
    assert bands.iloc[2] == "Q1 (lowest)" and bands.iloc[-1] == "Q4 (highest)"


def test_iqr_outliers_counts_tukey_fences():
    x = pd.DataFrame({"v": [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]})
    row = s.iqr_outliers(x, ["v"]).iloc[0]
    assert row["outliers"] == 1 and row["max"] == 100


def test_correlation_with_target_sorted_by_strength():
    df = pd.DataFrame({"churn": [0, 0, 1, 1], "a": [1, 2, 3, 4], "b": [1, 0, 1, 0]})
    out = s.correlation_with_target(df, ["b", "a"])
    assert out.index.tolist() == ["a", "b"] and out.loc["a", "pearson"] > 0.8


def test_rfm_scores_directions_and_missing_recency():
    f = pd.DataFrame(
        {
            "customer_id": range(1, 6),
            "recency_days": [1, 5, 20, 90, np.nan],
            "frequency_90d": [50, 30, 20, 5, 0],
            "monetary_90d_cents": [5000, 3000, 2000, 500, 0],
        }
    )
    r = s.rfm_scores(f)
    assert r["R"].iloc[0] > r["R"].iloc[3] and r["R"].iloc[4] == 1
    assert r["F"].iloc[0] == 5 and r["F"].iloc[4] == 1
    assert r["segment"].iloc[0] == "Champions"
    assert r[["R", "F", "M"]].min().min() >= 1 and r[["R", "F", "M"]].max().max() <= 5


def test_rfm_segment_rules_cover_all_cells():
    names = {s.rfm_segment(r, f) for r in range(1, 6) for f in range(1, 6)}
    assert names == {
        "Champions",
        "Loyal",
        "Recent, low frequency",
        "Hibernating",
        "At risk",
        "Needs attention",
    }


def test_trend_band_uses_tolerance():
    out = s.trend_band(pd.Series([-6, -5, 0, 5, 6]))
    assert out.tolist() == ["Declining", "Stable", "Stable", "Stable", "Growing"]


# ---------------------------------------------------------------- interactions and tests
def test_churn_crosstab_masks_small_cells():
    rows = pd.Series(["a"] * 60 + ["b"] * 10)
    cols = pd.Series(["x"] * 70)
    churn = pd.Series([1] * 30 + [0] * 30 + [1] * 5 + [0] * 5)
    out = s.churn_crosstab(rows, cols, churn, min_n=50)
    assert out["rate"].loc["a", "x"] == 0.5 and np.isnan(out["rate"].loc["b", "x"])
    assert out["n"].loc["b", "x"] == 10 and out["churned"].loc["a", "x"] == 30


def test_cramers_v_perfect_and_independent():
    # perfect association 2x2: chi2 = n -> V = 1
    assert s.cramers_v(100, 100, (2, 2)) == pytest.approx(1.0)
    assert s.cramers_v(0, 100, (3, 2)) == 0
    assert np.isnan(s.cramers_v(1, 10, (1, 2)))


def test_holm_adjust_matches_textbook_example():
    # sorted p = .01, .04, .03 -> Holm: .03, .06, .06 (monotone), capped at 1
    adjusted = s.holm_adjust([0.01, 0.04, 0.03])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])
    assert s.holm_adjust([0.8]) == [0.8] and max(s.holm_adjust([0.9, 0.95])) <= 1


def test_chi_square_hand_computed_2x2():
    # table [[30, 20], [10, 40]]: chi2 = 100 x (30*40 - 20*10)^2 / (50*50*40*60) = 16.667
    group = pd.Series(["a"] * 50 + ["b"] * 50)
    churn = pd.Series([0] * 30 + [1] * 20 + [0] * 10 + [1] * 40)
    out = s.chi_square_tests({"g": group}, churn, {"g": "Observed"}).iloc[0]
    assert out["chi2"] == pytest.approx(16.667, abs=1e-3) and out["dof"] == 1
    assert out["cramers_v"] == pytest.approx(np.sqrt(16.667 / 100), abs=1e-3)
    assert out["p_value"] < 0.001 and bool(out["significant"])


def test_chi_square_independent_variable_is_not_significant():
    rng = np.random.default_rng(1)
    churn = pd.Series(rng.integers(0, 2, 2000))
    noise = pd.Series(rng.choice(list("abcd"), 2000))
    out = s.chi_square_tests({"noise": noise}, churn, {"noise": "Simulated"}).iloc[0]
    assert out["p_holm"] > 0.05 and not bool(out["significant"]) and out["cramers_v"] < 0.1
