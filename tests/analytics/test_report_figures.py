"""Every report figure builds at its printed width and shows the numbers of the result files."""

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from analytics import report_figures as figures

WIDTHS = {
    "01_pipeline": 6.3,
    "02_age_balance_distribution": 6.3,
    "03_correlation": 4.6,
    "04_churn_by_age": 3.05,
    "05_churn_by_products": 3.05,
    "06_churn_by_country": 3.05,
    "07_churn_by_balance": 3.05,
    "08_age_products_heatmap": 4.6,
    "09_rfm_segments": 5.0,
    "10_channel_by_type": 3.05,
    "11_monthly_logins": 3.05,
    "12_factor_effects": 5.2,
    "13_precision_recall": 3.05,
    "14_net_value": 3.05,
    "15_shap_importance": 4.8,
    "16_persona_profiles": 6.3,
    "17_persona_risk": 5.2,
    "18_architecture": 6.3,
    "20_drift_psi": 5.4,
    "21_performance_by_batch": 6.3,
    "22_kpi_tree": 6.3,
}


@pytest.fixture
def build():
    """Build a figure in the report style and close it after the test."""
    with mpl.rc_context(figures.STYLE):
        yield lambda name: figures.FIGURES[name]()
    plt.close("all")


def test_every_figure_has_a_width():
    assert list(figures.FIGURES) == list(WIDTHS)


@pytest.mark.parametrize("name", WIDTHS)
def test_figure_fits_the_page(build, name):
    """Printed width as planned, no text under 8 pt, nothing cut by the edge, no title."""
    fig = build(name)
    assert fig.get_figwidth() == pytest.approx(WIDTHS[name])
    drawn = fig.get_tightbbox()  # in inches
    assert min(drawn.x0, drawn.y0) >= -1e-6
    assert drawn.x1 <= fig.get_figwidth() + 1e-6 and drawn.y1 <= fig.get_figheight() + 1e-6
    assert all(t.get_fontsize() >= 8 for t in fig.findobj(mpl.text.Text) if t.get_text())
    assert fig.get_suptitle() == ""
    assert all(ax.get_title() == "" for ax in fig.axes if ax.get_label() != "<colorbar>")


def test_pr_auc_matches_the_model_comparison(build):
    fig = build("13_precision_recall")
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert labels[:3] == ["XGBoost: 0.717", "Random forest: 0.704", "Logistic regression: 0.617"]


def test_net_value_matches_the_threshold_analysis():
    path = figures.CLASSIFICATION / "threshold_analysis.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    policies = {p["policy"]: p for p in report["test_policies"]}
    expected = {
        "validation": report["base_selection"]["validation_outcome"]["net_value_eur"],
        "test": policies["Business global (val, base)"]["net_value_eur"],
    }
    for split, curve in figures.net_value_curves().items():
        row = curve[np.isclose(curve["threshold"], figures.CHOSEN_THRESHOLD)].iloc[0]
        assert row["net_value_eur"] == pytest.approx(expected[split], abs=1)


def test_screenshot_keeps_the_result_card():
    assert figures.app_screenshot().size == (920, 788)
