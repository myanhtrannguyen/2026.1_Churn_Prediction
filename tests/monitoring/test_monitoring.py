"""Tests for the monitoring triggers (Module 7)."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring import run_monitoring as rm

LIMITS = pd.DataFrame(
    {"alert_below": {"roc_auc": 0.84, "f1": 0.55}, "retrain_below": {"roc_auc": 0.82, "f1": 0.53}}
)


@pytest.fixture(scope="module")
def results():
    reference, validation, batches = rm.load_data()
    limits = rm.performance_limits(validation, resamples=300)
    drift = rm.drift_table(reference, batches, rm.model_inputs())
    return batches, limits, drift, rm.performance_table(batches, limits)


@pytest.mark.parametrize(
    ("psi", "p_value", "expected"),
    [
        (0.05, 0.001, "OK"),  # unlikely to be chance, but too small to matter
        (0.15, 0.2, "OK"),  # large, but could be chance
        (0.15, 0.001, "ALERT"),
        (0.25, 0.001, "RETRAIN"),
    ],
)
def test_drift_status(psi, p_value, expected):
    assert rm.drift_status(psi, p_value) == expected


@pytest.mark.parametrize(
    ("auc", "f1", "expected"),
    [(0.86, 0.60, "OK"), (0.83, 0.60, "ALERT"), (0.86, 0.54, "ALERT"), (0.86, 0.50, "RETRAIN")],
)
def test_performance_status(auc, f1, expected):
    assert rm.performance_status({"roc_auc": auc, "f1": f1}, LIMITS) == expected


def test_psi_is_zero_without_change_and_grows_with_shift():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert rm.compute_psi(x, x) == pytest.approx(0)
    assert rm.compute_psi(x, x + 1) > rm.compute_psi(x, x + 0.3) > 0.05
    same = pd.Series(["a", "b"] * 500)
    assert rm.categorical_psi(same, same)[0] == pytest.approx(0)
    assert rm.categorical_psi(same, pd.Series(["a"] * 900 + ["b"] * 100))[0] > 0.25


def test_batches_use_different_customers_per_period(results):
    batches = results[0]
    ids = batches.groupby("batch_id")["customer_id"].agg(set)
    assert not ids["july_baseline"] & ids["stable"]
    assert ids["stable"] == ids["login_drift"] == ids["stress_test"]
    assert batches.groupby("batch_id")["as_of_date"].first()["july_baseline"] == "2025-07-01"


def test_each_batch_gets_the_expected_decision(results):
    _, _, drift, performance = results
    table = rm.decisions(drift, performance).set_index("Batch")
    assert table["Drift"].to_dict() == {
        "july_baseline": "OK",
        "stable": "OK",
        "login_drift": "ALERT",
        "stress_test": "RETRAIN",
    }
    assert table.loc["stress_test", "Performance"] == "RETRAIN"
    assert set(table.loc[["july_baseline", "stable", "login_drift"], "Performance"]) == {"OK"}


def test_limits_are_ordered(results):
    limits = results[1]
    assert (limits["retrain_below"] < limits["alert_below"]).all()
    assert (limits["alert_below"] < limits["validation"]).all()


def test_batches_without_labels_wait_for_performance(results):
    batches, limits, drift, _ = results
    unlabelled = batches[batches["batch_id"] == "stable"].assign(churn=np.nan)
    performance = rm.performance_table(pd.concat([unlabelled, batches.head(1000)]), limits)
    assert performance["batch_id"].tolist() == ["july_baseline"]
    table = rm.decisions(drift, performance).set_index("Batch")
    assert table.loc["stable", "Performance"] == "Labels not known yet"


def test_history_replaces_a_batch_and_adds_a_new_one(tmp_path):
    path = tmp_path / "history.csv"
    first = pd.DataFrame({"as_of_date": ["2025-07-01"], "batch_id": ["a"], "f1": [0.5]})
    rm.update_history(path, first)
    second = pd.DataFrame(
        {"as_of_date": ["2025-08-01", "2025-07-01"], "batch_id": ["b", "a"], "f1": [0.7, 0.6]}
    )
    history = rm.update_history(path, second)
    assert history["batch_id"].tolist() == ["a", "b"] and history["f1"].tolist() == [0.6, 0.7]
    assert len(pd.read_csv(path)) == 2
