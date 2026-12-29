import json

import pytest

from analytics import strategy


@pytest.fixture(scope="module")
def customers():
    return strategy.scored_test_customers()


def test_matrix_covers_every_test_customer_once(customers):
    matrix = strategy.persona_risk_matrix(customers)
    assert len(matrix) == 9 and matrix["customers"].sum() == 2000
    assert matrix["churned"].sum() == customers["churn"].sum() == 383
    assert (matrix["small_group"] == (matrix["customers"] < 300)).all()
    assert (
        (matrix["ci_low"] <= matrix["churn_rate"]) & (matrix["churn_rate"] <= matrix["ci_high"])
    ).all()


def test_contact_value_matches_the_model_report(customers):
    """Same totals as Member 3's threshold analysis (business_metrics in the model metadata)."""
    expected = json.loads(strategy.METADATA.read_text())["business_metrics"]["test"]
    table = strategy.contact_value(customers, 0.20).set_index(["policy", "persona"])
    total = table.loc[("Contact every high-risk customer", "All personas")]
    assert total["contacted"] == expected["flagged"]
    assert total["net_value_eur"] == pytest.approx(expected["net_value_eur"], abs=1)


def test_personas_add_up_to_the_total(customers):
    table = strategy.contact_value(customers, 0.20)
    for _, group in table.groupby("policy"):
        parts = group[group["persona"] != "All personas"]
        total = group[group["persona"] == "All personas"].iloc[0]
        assert parts["contacted"].sum() == total["contacted"]
        assert parts["net_value_eur"].sum() == pytest.approx(total["net_value_eur"])
