"""Member 1's published figures must agree with this package's recomputation."""

import pytest

from analytics.data_loading import load_generated, load_raw
from analytics.m1_reconciliation import reconcile


@pytest.fixture(scope="module")
def table():
    return reconcile(load_raw(), load_generated())


def test_all_member1_figures_reproduce(table):
    assert table["match"].all(), table.loc[~table["match"]].to_string()


def test_covers_both_member1_documents(table):
    assert set(table["source"]) == {
        "docs/eda/eda_raw_insights.txt",
        "docs/eda/eda_generated_insights.txt",
    }
    assert len(table) >= 40
