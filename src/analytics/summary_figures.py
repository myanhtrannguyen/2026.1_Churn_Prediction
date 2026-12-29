"""Figures that combine the work of several modules, for the project summary.

Usage (from the repository root):
    python src/analytics/summary_figures.py
Writes PNG files to reports/summary_figures/. Run src/analytics/strategy.py first.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "summary_figures"
STRATEGY = ROOT / "reports" / "strategy"
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from analytics.report_figures import architecture as report_architecture  # noqa: E402

BLUE, RED, LIGHT, INK, MUTED = "#257de0", "#e0245e", "#84b9f3", "#14233b", "#51607a"
PERSONAS = [
    "Core Steady Banking Users",
    "High-Activity Digital Loyalists",
    "High-Friction Service Risk",
]

mpl.rcParams.update(
    {
        "savefig.dpi": 200,
        "font.size": 10,
        "text.color": INK,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": INK,
    }
)


def _title(fig: Figure, title: str, subtitle: str) -> None:
    height = fig.get_figheight()
    fig.text(0.015, 1 - 0.14 / height, title, va="top", fontsize=13, fontweight="bold")
    fig.text(0.015, 1 - 0.46 / height, subtitle, va="top", fontsize=9, color=MUTED)


def architecture() -> Figure:
    """The architecture figure of the report, with wider columns for the README."""
    return report_architecture(columns=(1.56, 0.2, 0.1, 0.11), sizes=(10, 9.5, 8.3))


def persona_profiles() -> Figure:
    """Behaviour of the three personas, on all 10,000 customers."""
    data = pd.read_csv(ROOT / "reports" / "segmentation" / "persona_summary.csv")
    data = data.set_index("persona").loc[PERSONAS]
    panels = [
        ("Transactions, 90 days", data["frequency_90d"], "{:.0f}"),
        ("App logins, 3 months", data["logins_3m"], "{:.0f}"),
        ("Complaints, 3 months", data["complaints_3m"], "{:.2f}"),
        ("Observed churn rate", data["churn_rate"], "{:.1%}"),
    ]
    labels = [f"{p}\n({int(n):,} customers)" for p, n in data["total_customers"].items()]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True)
    for ax, (name, values, fmt) in zip(axes, panels, strict=True):
        color = RED if "churn" in name else BLUE
        ax.barh(range(3), values, height=0.55, color=color)
        for i, value in enumerate(values):
            ax.text(value + values.max() * 0.03, i, fmt.format(value), va="center", fontsize=9)
        ax.set_xlim(0, values.max() * 1.28)
        ax.set_title(name)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(3), labels)
    axes[0].invert_yaxis()
    _title(
        fig,
        "Average behaviour and churn rate of the three personas",
        "Behaviour is simulated; the churn label is observed (Kaggle). n = 10,000 customers",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    return fig


def persona_risk() -> Figure:
    """Observed churn for each persona and risk band on the test customers."""
    data = pd.read_csv(STRATEGY / "persona_risk_matrix.csv")
    bands = ["low", "medium", "high"]
    rates = data.pivot(index="persona", columns="risk_band", values="churn_rate").loc[
        PERSONAS, bands
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    cmap = LinearSegmentedColormap.from_list("blue", ["#eef5fd", LIGHT, BLUE])
    ax.imshow(rates, cmap=cmap, vmin=0, vmax=0.6, aspect="auto")
    cells = data.set_index(["persona", "risk_band"])
    for (row, col), rate in np.ndenumerate(rates.to_numpy()):
        cell = cells.loc[(PERSONAS[row], bands[col])]
        color = "white" if rate > 0.4 else INK
        ax.text(
            col,
            row - 0.14,
            f"{rate:.0%}",
            ha="center",
            va="center",
            fontsize=15,
            weight="bold",
            color=color,
        )
        note = f"{int(cell['customers'])} customers\n95% interval {cell['ci_low']:.0%} to {cell['ci_high']:.0%}"
        ax.text(col, row + 0.22, note, ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(
        range(3),
        [
            "Low risk\n(score below 0.10)",
            "Medium risk\n(0.10 to 0.20)",
            "High risk\n(0.20 or more)",
        ],
    )
    names = [
        "Core Steady\nBanking Users",
        "High-Activity\nDigital Loyalists",
        "High-Friction\nService Risk",
    ]
    ax.set_yticks(range(3), names)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    _title(
        fig,
        "Observed churn rate by persona and risk band",
        "Test customers, not used for training. n = 2,000",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


FIGURES = {
    "01_architecture.png": architecture,
    "02_persona_profiles.png": persona_profiles,
    "03_persona_risk_matrix.png": persona_risk,
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in FIGURES.items():
        fig = build()
        fig.savefig(OUT_DIR / name)
        plt.close(fig)
        print(f"Wrote {(OUT_DIR / name).relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
