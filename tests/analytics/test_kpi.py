import pandas as pd
import pytest

from analytics import kpi
from analytics.kpi import EconomicsParams

P = EconomicsParams(
    net_interest_margin=0.02,
    fee_per_product=30,
    horizon_years=3,
    discount_rate=0.10,
    contact_cost=5,
    offer_cost_share=0.20,
    offer_success_rate=0.30,
)


def test_churn_rate():
    assert kpi.churn_rate(pd.Series([1, 0, 0, 0])) == 0.25
    with pytest.raises(ValueError):
        kpi.churn_rate(pd.Series([], dtype=int))


def test_annual_margin_hand_computed():
    # 50,000 EUR x 2% + 2 products x 30 = 1,000 + 60
    m = kpi.annual_margin(pd.Series([50_000, 0]), pd.Series([2, 1]), P)
    assert m.tolist() == [1060, 30]


def test_clv_hand_computed():
    # q = 0.8 / 1.1; H = 3 -> factor = 1 + q + q^2
    q = 0.8 / 1.1
    out = kpi.clv(pd.Series([1000.0]), churn=0.2, p=P)
    assert out.iloc[0] == pytest.approx(1000 * (1 + q + q**2))


def test_clv_fractional_horizon_between_integer_horizons():
    def at(h):
        p = EconomicsParams(**{**P.__dict__, "horizon_years": h})
        return kpi.clv(pd.Series([100.0]), 0.2, p).iloc[0]

    assert at(3) < at(3.5) < at(4)


def test_clv_zero_margin_and_invalid_churn():
    assert kpi.clv(pd.Series([0.0]), 0.2, P).iloc[0] == 0
    with pytest.raises(ValueError):
        kpi.clv(pd.Series([1.0]), 1.0, P)


def test_contact_cost_is_fixed_plus_share_of_margin():
    cost = kpi.contact_cost_eur(pd.Series([0.0, 1000.0]), P)
    assert cost.tolist() == [5, 205]  # 5 + 0.2 x margin


def test_break_even_probability():
    # cost 20 / (0.3 x 400) = 1/6
    assert kpi.break_even_probability(400, 20, P) == pytest.approx(20 / 120)
    assert kpi.break_even_probability(50, 20, P) > 1  # never worth contacting


def test_break_even_approaches_a_limit_for_high_value_customers():
    # With cost = c + k x m and CLV = f x m, break-even -> k / (success x f) as m grows.
    margin = pd.Series([1e9])
    value = kpi.clv(margin, 0.2, P)
    be = kpi.break_even_probability(value, kpi.contact_cost_eur(margin, P), P).iloc[0]
    factor = value.iloc[0] / margin.iloc[0]
    assert be == pytest.approx(0.20 / (0.30 * factor), rel=1e-6)


def test_expected_net_value_sign_matches_break_even():
    clv_eur, cost = pd.Series([400.0, 400.0]), pd.Series([20.0, 20.0])
    net = kpi.expected_net_value(pd.Series([0.10, 0.30]), clv_eur, cost, P)
    assert net.iloc[0] < 0 < net.iloc[1]


def test_campaign_outcome_hand_computed():
    y = pd.Series([1, 1, 0, 0, 1])
    score = pd.Series([0.9, 0.8, 0.7, 0.2, 0.1])
    clv_eur = pd.Series([100.0, 200.0, 300.0, 400.0, 500.0])
    cost = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    r = kpi.campaign_outcome(y, score, clv_eur, cost, 0.5, P)
    # flagged customers 0,1,2; true positives 0,1; saved = 0.3 x (100 + 200) = 90; cost = 10+20+30
    assert r["flagged"] == 3
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)
    assert r["saved_clv_eur"] == pytest.approx(90) and r["cost_eur"] == 60
    assert r["net_value_eur"] == pytest.approx(30) and r["roi"] == pytest.approx(0.5)


def test_campaign_outcome_flags_nobody():
    y, score = pd.Series([1, 0]), pd.Series([0.1, 0.2])
    ones = pd.Series([1.0, 1.0])
    r = kpi.campaign_outcome(y, score, ones, ones, 0.9, P)
    assert r["flagged"] == 0 and r["net_value_eur"] == 0 and r["roi"] == 0


def test_optimal_threshold_separates_churners_from_non_churners():
    y = pd.Series([1] * 50 + [0] * 50)
    score = pd.Series([0.9] * 50 + [0.1] * 50)
    clv_eur, cost = pd.Series([1000.0] * 100), pd.Series([20.0] * 100)
    curve = kpi.threshold_curve(y, score, clv_eur, cost, P)
    # Any threshold in (0.1, 0.9] flags exactly the churners; the first such grid point wins.
    assert kpi.optimal_threshold(curve) == 0.11


def test_sensitivity_orders_cases_by_value():
    frame = pd.DataFrame({"balance": [0.0, 80_000.0], "products_number": [1, 2]})
    s = kpi.sensitivity(frame, churn=0.2).set_index("case")
    low, base, high = (s.loc[c, "mean_clv_eur"] for c in ("low", "base", "high"))
    assert low < base < high


def test_worked_example_in_kpi_doc_matches_code():
    """docs/business/kpi_definitions.md section 4 (base assumptions, churn 20.37%)."""
    p = EconomicsParams.from_case("base")
    balance, products = pd.Series([100_000.0, 0.0]), pd.Series([2, 1])
    margin = kpi.annual_margin(balance, products, p)
    value = kpi.clv(margin, 0.2037, p)
    cost = kpi.contact_cost_eur(margin, p)
    be = kpi.break_even_probability(value, cost, p)
    assert margin.tolist() == [2060, 30]
    assert value.round(0).tolist() == [5978, 87]
    assert cost.round(0).tolist() == [417, 11]
    assert be.round(3).tolist() == [0.233, 0.421]


def test_doc_assumption_table_matches_config():
    """The assumption table in the KPI doc must list the same low/base/high values."""
    from pathlib import Path

    from analytics.config import ASSUMPTIONS, REPO_ROOT

    doc = (Path(REPO_ROOT) / "docs" / "business" / "kpi_definitions.md").read_text()
    assert set(ASSUMPTIONS) == {
        "net_interest_margin",
        "fee_per_product",
        "horizon_years",
        "discount_rate",
        "contact_cost",
        "offer_cost_share",
        "offer_success_rate",
    }
    a = ASSUMPTIONS
    assert (
        f"| {a['fee_per_product'].low:.0f} | {a['fee_per_product'].base:.0f} | {a['fee_per_product'].high:.0f} |"
        in doc
    )
    assert (
        f"| {a['contact_cost'].low:.0f} | {a['contact_cost'].base:.0f} | {a['contact_cost'].high:.0f} |"
        in doc
    )
    assert (
        f"| {a['horizon_years'].low:.0f} | {a['horizon_years'].base:.0f} | {a['horizon_years'].high:.0f} |"
        in doc
    )
