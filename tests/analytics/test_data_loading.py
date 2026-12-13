import pandas as pd
import pytest

from analytics.data_loading import SIMULATED_FEATURES, customer_frame, load_generated, load_raw


@pytest.fixture(scope="module")
def raw():
    return load_raw()


@pytest.fixture(scope="module")
def generated():
    return load_generated()


def test_raw_matches_documented_counts(raw):
    assert len(raw) == 10_000
    assert raw["churn"].sum() == 2_037
    assert raw["churn"].mean() == pytest.approx(0.2037)


def test_generated_row_counts_match_readme(generated):
    assert {k: len(v) for k, v in generated.items()} == {
        "transactions": 506_854,
        "customer_monthly_activity": 60_000,
        "customer_features": 10_000,
        "monitoring_batches": 2_000,
    }


def test_customer_frame_is_one_row_per_customer_and_keeps_label(raw, generated):
    frame = customer_frame(raw, generated["customer_features"])
    assert len(frame) == len(raw) and frame["customer_id"].is_unique
    assert frame["churn"].equals(raw["churn"])
    assert set(SIMULATED_FEATURES) <= set(frame.columns)
    # only recency may be blank (14 customers had no transactions in six months)
    nulls = frame[list(SIMULATED_FEATURES)].isna().sum()
    assert nulls.drop("recency_days").sum() == 0
    assert nulls["recency_days"] == 14


def test_load_raw_rejects_duplicate_ids(tmp_path, raw):
    bad = pd.concat([raw.head(2), raw.head(1)])
    path = tmp_path / "bad.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        load_raw(path)
