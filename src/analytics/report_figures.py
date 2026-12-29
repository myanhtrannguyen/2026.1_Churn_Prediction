"""All figures of the final report, in one publication style and at their printed size.

Usage (from the repository root):
    python src/analytics/report_figures.py              # every figure
    python src/analytics/report_figures.py 13 14        # only the figures with these numbers
Writes each figure as PDF (vector) and PNG (300 dpi) to reports/final_report/figures/.
The figures carry no title: the caption in the report has that role.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path as FilePath

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

ROOT = FilePath(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from analytics import eda_stats as stats  # noqa: E402
from analytics.config import COLORS, FONTS_DIR  # noqa: E402
from analytics.data_loading import load_generated, load_raw  # noqa: E402
from analytics.kpi import EconomicsParams  # noqa: E402
from src.models.classification.scoring import ChurnScorer  # noqa: E402
from src.models.classification.thresholds import (  # noqa: E402
    business_threshold_curve,
    customer_economics,
)

for font_file in FONTS_DIR.glob("*.ttf"):
    font_manager.fontManager.addfont(font_file)

REPORTS = ROOT / "reports"
OUT_DIR = REPORTS / "final_report" / "figures"
EDA_TABLES = REPORTS / "eda" / "tables"
CLASSIFICATION = REPORTS / "classification"
MONITORING = REPORTS / "monitoring"
SCREENSHOT = REPORTS / "summary_figures" / "04_app_high_risk.png"
SCREENSHOT_BOX = (140, 20, 1060, 808)  # drops the empty sides and the comparison charts below

BLUE, RED, LIGHT = COLORS["primary"], COLORS["secondary"], COLORS["tertiary"]
INK, MUTED, GREY = COLORS["ink"], COLORS["ink_muted"], COLORS["neutral"]
PALE_BLUE, PALE_RED = "#f1f7fe", "#f8bccd"
SMALL, BODY, VALUE = 8, 9, 9.5  # font sizes in points, as printed
CHOSEN_THRESHOLD = 0.2
EDGE = {"edgecolor": INK, "linewidth": 0.9}
MARKER = {"mec": INK, "mew": 0.9}
ERROR_BAR = {"color": INK, "elinewidth": 1.0, "capsize": 2.5, "capthick": 1.0, "zorder": 4}
AVERAGE_LINE = {"color": INK, "linestyle": (0, (4, 3)), "linewidth": 1.0}
CHURN_MAP = LinearSegmentedColormap.from_list("churn", ["#ffffff", RED])
DIVERGING_MAP = LinearSegmentedColormap.from_list("diverging", [BLUE, "#ffffff", RED])

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "DejaVu Sans"],
    "font.size": BODY,
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": BODY,
    "axes.labelpad": 3,
    "axes.linewidth": 1.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.unicode_minus": False,
    "hatch.linewidth": 0.9,
    "legend.frameon": False,
    "legend.fontsize": SMALL,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.35,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42,  # keep text editable in the PDF
}

FACTOR_NAMES = {
    "credit_score": "Credit score",
    "age": "Age",
    "tenure": "Tenure",
    "balance": "Balance",
    "products_number": "Number of products",
    "estimated_salary": "Estimated salary",
    "credit_card": "Credit card",
    "active_member": "Active member",
    "country": "Country",
    "gender": "Gender",
    "churn": "Churn",
    "churn_probability": "Churn score",
    "logins_last_month": "Logins, last month",
    "logins_3m": "Logins, last 3 months",
}
PERSONA_LABELS = {
    "Core Steady Banking Users": "Core Steady\nBanking Users",
    "High-Activity Digital Loyalists": "High-Activity\nDigital Loyalists",
    "High-Friction Service Risk": "High-Friction\nService Risk",
}
BATCH_LABELS = {
    "july_baseline": "July\nbaseline",
    "stable": "August\nstable",
    "login_drift": "August\nlogin drift",
    "stress_test": "August\nstress test",
}


# ---------------------------------------------------------------- data
@lru_cache(maxsize=1)
def _raw() -> pd.DataFrame:
    return load_raw()


@lru_cache(maxsize=1)
def _generated() -> dict[str, pd.DataFrame]:
    return load_generated()


def scored_test_customers(model: str) -> tuple[pd.Series, pd.Series]:
    """(churn label, score) of the 2,000 test customers for one model on profile columns only."""
    scores = pd.read_csv(CLASSIFICATION / "model_test_scores.csv")
    chosen = scores[
        (scores["model"] == model)
        & (scores["treatment"] == "none")
        & (scores["feature_set"] == "profile_only")
    ]
    joined = chosen.merge(_raw()[["customer_id", "churn"]], on="customer_id", validate="1:1")
    return joined["churn"], joined["score"]


@lru_cache(maxsize=1)
def net_value_curves() -> dict[str, pd.DataFrame]:
    """Net value per threshold on validation and test, computed as in threshold_analysis.py."""
    params = EconomicsParams.from_case("base")
    splits = pd.read_csv(ROOT / "data" / "splits" / "splits.csv")[["customer_id", "split"]]
    frame = _raw().merge(splits, on="customer_id", validate="1:1")
    train_churn = frame.loc[frame["split"] == "train", "churn"].mean()
    scorer = ChurnScorer()
    curves = {}
    for split in ("validation", "test"):
        part = frame[frame["split"] == split]
        value = customer_economics(part, train_churn, params)
        score = scorer.score_frame(part)["churn_probability"]
        curves[split] = business_threshold_curve(
            part["churn"], score, value["clv_eur"], value["contact_cost_eur"], params
        )
    return curves


# ---------------------------------------------------------------- drawing helpers
def _figure(width: float, height: float, left: float, right: float, bottom: float, top: float):
    """One axes with margins given in inches, so figures of one size share one plot area."""
    fig = plt.figure(figsize=(width, height))
    size = ((width - left - right) / width, (height - bottom - top) / height)
    return fig, fig.add_axes((left / width, bottom / height, *size))


def _panels(ncols, width, height, left, right, bottom, top, gap, **kwargs):
    """A row of equal axes, with margins and gap given in inches."""
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), **kwargs)
    panel = (width - left - right - gap * (ncols - 1)) / ncols
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=gap / panel,
    )
    return fig, axes


def _note(ax: Axes, text: str, point, shift, coords="data", **style) -> None:
    """Text placed at a point plus a shift in printer's points."""
    ax.annotate(text, point, shift, coords, "offset points", **style)


def _panel_label(ax: Axes, letter: str) -> None:
    _note(ax, letter, (0, 1), (-28, 4), "axes fraction", fontsize=10, weight="bold")


def _percent_axis(axis, step: float) -> None:
    axis.set_major_locator(MultipleLocator(step))
    axis.set_major_formatter(PercentFormatter(1, decimals=0))


def _interval(table: pd.DataFrame) -> np.ndarray:
    """Distances from the rate to both ends of its interval; clipped against rounding noise."""
    rate = table["churn_rate"]
    return np.clip([rate - table["ci_low"], table["ci_high"] - rate], 0, None)


def _heatmap_axes(ax: Axes, columns: list[str], rows: list[str]) -> None:
    """Tick labels, white lines between the cells and no frame."""
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(0.5, len(columns) - 1), minor=True)
    ax.set_yticks(np.arange(0.5, len(rows) - 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)


def _cell(ax: Axes, col: int, row: int, value: str, note: str, color: str) -> None:
    """Bold value with a small note under it."""
    style = {"ha": "center", "color": color}
    _note(ax, value, (col, row), (0, 0), va="bottom", fontsize=VALUE, weight="bold", **style)
    _note(ax, note, (col, row), (0, -1.5), va="top", fontsize=SMALL, **style)


# ---------------------------------------------------------------- diagrams
def _canvas(width: float, height: float):
    """Empty axes whose data units are inches."""
    fig, ax = _figure(width, height, 0, 0, 0, 0)
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def _frame(ax: Axes, x: float, y: float, width: float, height: float, **style) -> None:
    shape = "round,pad=0,rounding_size=0.06"
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=shape, **style))


def _box(ax: Axes, x: float, y: float, width: float, height: float, name: str, fact: str) -> None:
    """Rounded box with a bold name and a small fact under it, centred as one block."""
    _frame(ax, x, y, width, height, facecolor=PALE_BLUE, edgecolor=BLUE, linewidth=0.9)
    names, facts = name.split("\n"), fact.split("\n")
    capital, name_step, fact_step, gap = 0.085, 0.135, 0.13, 0.17  # inches between baselines
    block = capital + name_step * (len(names) - 1) + gap + fact_step * (len(facts) - 1)
    baseline = y + (height + block) / 2 - capital
    for line in names:
        ax.text(x + width / 2, baseline, line, ha="center", fontsize=8.5, weight="bold")
        baseline -= name_step
    baseline += name_step - gap
    for line in facts:  # one text per line keeps the line spacing equal in every box
        ax.text(x + width / 2, baseline, line, ha="center", fontsize=SMALL)
        baseline -= fact_step


def _rounded_path(points, radius: float = 0.06) -> Path:
    """Path through the points with a small curve at every turn."""
    points = [np.array(p, dtype=float) for p in points]
    vertices, codes = [points[0]], [Path.MOVETO]
    for before, corner, after in zip(points, points[1:], points[2:], strict=False):
        start, end = (
            corner + radius * (side - corner) / np.linalg.norm(side - corner)
            for side in (before, after)
        )
        vertices += [start, corner, end]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    return Path([*vertices, points[-1]], [*codes, Path.LINETO])


def _connect(ax: Axes, *points) -> None:
    """Arrow through the points, in inches, with rounded turns."""
    head = "-|>,head_length=3.2,head_width=1.7"
    path = _rounded_path(points)
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle=head, mutation_scale=1.6, color=INK))


def pipeline() -> Figure:
    """Steps of the project in two rows; the two models are the two branches."""
    fig, ax = _canvas(6.3, 2.5)
    width, height, gap = 1.08, 0.92, 0.2
    top_row, low_row, upper_bus, lower_bus = 1.53, 0.27, 1.36, 0.08
    rows = {
        top_row: [
            ("Business\nquestion, KPIs", "churn rate, CLV,\nretention cost"),
            ("Data\ngeneration", "10,000 customers,\n506,854 simulated\ntransactions"),
            ("Exploration", "9 profile factors,\n6 behaviour\ngroupings"),
            ("Cleaning", "6 rules, tested\nwith 245 added\nerrors"),
            ("Feature\nengineering", "transactions,\nlogins, trends,\ncomplaints"),
        ],
        low_row: [
            ("Churn model", "XGBoost,\nthreshold 0.20"),
            ("Segmentation", "K-means,\n3 personas"),
            ("Deployment", "FastAPI service,\nStreamlit app"),
            ("Monitoring", "PSI, ROC-AUC\nand F1 triggers"),
            ("Retention\nstrategy", "action by persona\nand risk band"),
        ],
    }
    left = [0.05 + i * (width + gap) for i in range(5)]
    middle = [x + width / 2 for x in left]
    for y, boxes in rows.items():
        for x, (name, fact) in zip(left, boxes, strict=True):
            _box(ax, x, y, width, height, name, fact)
    for i in range(4):
        _connect(ax, (left[i] + width, top_row + height / 2), (left[i + 1], top_row + height / 2))
    for x in middle[:2]:  # the features feed both models
        turn = (middle[4], upper_bus), (x, upper_bus)
        _connect(ax, (middle[4], top_row), *turn, (x, low_row + height))
    for start, end in ((middle[0], middle[4]), (middle[1], middle[2])):
        # both models feed the service and the strategy
        turn = (start, lower_bus), (end, lower_bus)
        _connect(ax, (start, low_row), *turn, (end, low_row))
    _connect(ax, (left[2] + width, low_row + height / 2), (left[3], low_row + height / 2))
    return fig


def architecture(
    columns: tuple[float, float, float, float] = (1.2, 0.075, 0.0, 0.09),
    sizes: tuple[float, float, float] = (9.5, 8.8, 8.0),
) -> Figure:
    """Stages from the data to the staff app (blue) and the monitoring loop below them (red).

    ``columns`` holds the stage width, the gap between stages, the outer margin and the space
    around a box, in inches. ``sizes`` holds the font sizes of stages, box names and facts.
    The README draws the same figure with wider columns.
    """
    width, gap, left, inner = columns
    stage_size, name_size, fact_size = sizes
    lefts = [left + i * (width + gap) for i in range(5)]
    total = lefts[-1] + width + left
    fig = plt.figure(figsize=(total, 4.55))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, total), ylim=(0, 4.55))
    ax.axis("off")

    font = {"family": ["Lato", "DejaVu Sans"]}

    def frame(x, y, w, h, radius, **style):
        shape = f"round,pad=0,rounding_size={radius}"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=shape, **style))

    def box(column, y, height, name, facts, color=BLUE, filled=False):
        x, w = lefts[column] + inner, width - 2 * inner
        face = color if filled else "white"
        frame(x, y, w, height, 0.07, facecolor=face, edgecolor=color, linewidth=1.2, zorder=3)
        lines = [(t, name_size, "bold", 0.165) for t in name.split("\n")]
        lines += [(t, fact_size, "normal", 0.15) for t in facts.split("\n")]
        baseline = y + (height + sum(step for *_, step in lines) + 0.05) / 2 - 0.125
        for k, (text, size, weight, step) in enumerate(lines):
            if weight == "normal" and lines[k - 1][2] == "bold":
                baseline -= 0.05
            ink = "white" if filled else INK if weight == "bold" else MUTED
            ax.text(
                x + w / 2,
                baseline,
                text,
                ha="center",
                size=size,
                weight=weight,
                color=ink,
                zorder=4,
                **font,
            )
            baseline -= step

    def arrow(*points, color=MUTED, dashed=False):
        style = {"linestyle": (0, (4, 2.5)) if dashed else "-", "color": color, "linewidth": 1.4}
        head = "-|>,head_length=4.5,head_width=2.4"
        path = _rounded_path(points, radius=0.08)
        ax.add_patch(
            FancyArrowPatch(path=path, arrowstyle=head, mutation_scale=1, zorder=5, **style)
        )

    top, middle = 1.72, 2.92
    for x, stage in zip(lefts, ["Data", "Features", "Models", "Service", "Use"], strict=True):
        frame(x, top, width, 2.73, 0.1, facecolor="#eef5fd", edgecolor="none")
        ax.text(
            x + width / 2,
            4.2,
            stage,
            ha="center",
            size=stage_size,
            weight="bold",
            color=BLUE,
            **font,
        )
    box(0, 3.02, 0.98, "Customer\nprofiles", "10,000 customers\nfrom Kaggle")
    box(0, 1.86, 0.98, "Simulated\nbehaviour", "transactions,\nlogins, complaints")
    box(1, 2.4, 1.04, "Feature table", "23 inputs, one row\nper customer")
    box(2, 3.02, 0.98, "Churn model", "XGBoost,\nrisk score")
    box(2, 1.86, 0.98, "Segmentation", "K-means,\n3 personas")
    box(3, 2.4, 1.04, "Prediction API", "FastAPI: risk,\npersona, action", filled=True)
    box(4, 2.4, 1.04, "Staff app", "Streamlit: look up\none customer", filled=True)

    def edges(column):
        return lefts[column] + inner, lefts[column] + width - inner

    for column in (0, 2):  # two boxes join into the single box of the next stage
        start, end = edges(column)[1], edges(column + 1)[0]
        for y in (3.51, 2.35):
            arrow((start, y), ((start + end) / 2, y), ((start + end) / 2, middle), (end, middle))
    start, end = edges(1)[1], edges(2)[0]
    for y in (3.51, 2.35):
        arrow((start, middle), ((start + end) / 2, middle), ((start + end) / 2, y), (end, y))
    arrow((edges(3)[1], middle), (edges(4)[0], middle))

    frame(left, 0.1, total - 2 * left, 1.27, 0.1, facecolor="#fdf0f4", edgecolor="none")
    ax.text(
        lefts[0] + inner,
        1.12,
        "Monthly monitoring",
        size=stage_size,
        weight="bold",
        color=RED,
        **font,
    )
    steps = [
        ("New batch", "customers of\none month"),
        ("Drift check", "PSI and\nstatistical test"),
        ("Performance", "ROC-AUC and F1\non churn labels"),
        ("Status", "OK, alert\nor retrain"),
        ("Dashboard", "history of\nall batches"),
    ]
    for column, (name, facts) in enumerate(steps):
        box(column, 0.22, 0.76, name, facts, color=RED)
        if column:
            arrow((edges(column - 1)[1], 0.6), (edges(column)[0], 0.6))
    status, models = lefts[3] + width / 2, lefts[2] + width / 2
    arrow((status, 0.98), (status, 1.5), (models, 1.5), (models, top), color=RED, dashed=True)
    ax.text(
        status + 0.08, 1.5, "retrain", va="center", size=fact_size, weight="bold", color=RED, **font
    )
    return fig


def kpi_tree() -> Figure:
    """Outcome, drivers and levers of the retention decision."""
    fig, ax = _canvas(6.3, 2.6)
    width, gap, left = 1.72, 0.18, 0.72
    columns = [left + i * (width + gap) for i in range(3)]
    middle = [x + width / 2 for x in columns]
    levels = {
        "Outcome": (2.0, 0.54, columns[1:2], [("Net value of retention", "EUR")]),
        "Drivers": (
            1.05,
            0.62,
            columns,
            [
                ("Churn rate", "customers who leave /\nall customers"),
                ("Customer lifetime value", "CLV, margin over 5 years"),
                ("Retention cost", "contact plus offer"),
            ],
        ),
        "Levers": (
            0.08,
            0.62,
            columns,
            [
                ("Who to contact", "churn score\nand threshold"),
                ("How to contact", "persona\nand action"),
                ("When an offer pays off", "break-even check"),
            ],
        ),
    }
    for level, (y, height, lefts, boxes) in levels.items():
        ax.text(0.05, y + height / 2, level, va="center", weight="bold", color=MUTED)
        for x, (name, fact) in zip(lefts, boxes, strict=True):
            _box(ax, x, y, width, height, name, fact)
    for low, high in ((1.67, 2.0), (0.7, 1.05)):  # gaps between the levels
        bus = (low + high) / 2
        ax.plot([middle[0], middle[2]], [bus, bus], color=INK, lw=1.0, solid_capstyle="butt")
        for x in middle:
            top = high if high < 2 or x == middle[1] else bus
            ax.plot([x, x], [low, top], color=INK, lw=1.0, solid_capstyle="projecting")
    return fig


# ---------------------------------------------------------------- exploration
def age_balance_distribution() -> Figure:
    raw = _raw()
    fig, axes = _panels(2, 6.3, 2.4, 0.58, 0.1, 0.42, 0.24, 0.6)
    panels = [
        (raw["age"], np.arange(15, 100, 5), "Age (years)", 0.1),
        (raw["balance"] / 1000, np.arange(0, 270, 10), "Balance (thousand EUR)", 0.1),
    ]
    for ax, letter, (values, bins, name, step) in zip(axes, "ab", panels, strict=True):
        for label, color in ((0, BLUE), (1, RED)):
            group = values[raw["churn"] == label]
            share = {"weights": np.full(len(group), 1 / len(group)), "bins": bins}
            ax.hist(group, histtype="stepfilled", facecolor=color, alpha=0.22, **share)
            ax.hist(group, histtype="step", edgecolor=color, linewidth=1.4, **share)
        ax.set(xlabel=name, xlim=(bins[0], bins[-1]), ylabel="Share of the group")
        _percent_axis(ax.yaxis, step)
        _panel_label(ax, letter)
    _note(axes[1], "Zero balance", (10, 0.36), (5, 0), fontsize=SMALL)
    names = ((BLUE, "Stayed"), (RED, "Churned"))
    handles = [Patch(facecolor=(c, 0.22), edgecolor=c, lw=1.4, label=name) for c, name in names]
    axes[0].legend(handles=handles, loc="upper right")
    return fig


def correlation() -> Figure:
    table = pd.read_csv(EDA_TABLES / "correlation_observed.csv", index_col=0)
    names = [FACTOR_NAMES[c] for c in table.columns]
    values = np.ma.masked_array(table, np.triu(np.ones(table.shape, dtype=bool)))[1:, :-1]
    limit = 0.4
    fig, ax = _figure(4.6, 3.9, 1.28, 0.1, 0.98, 0.1)
    image = ax.imshow(values, cmap=DIVERGING_MAP, vmin=-limit, vmax=limit, aspect="auto")
    _heatmap_axes(ax, names[:-1], names[1:])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for (row, col), value in np.ma.ndenumerate(values):
        label = f"{value:.2f}".replace("-0.00", "0.00")
        weight = "bold" if abs(value) >= 0.1 else "normal"
        ax.text(col, row, label, ha="center", va="center_baseline", fontsize=SMALL, weight=weight)
    scale = ax.inset_axes((0.55, 0.84, 0.4, 0.035))  # in the empty upper triangle
    bar = fig.colorbar(image, cax=scale, orientation="horizontal", ticks=[-limit, 0, limit])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    bar.ax.set_title("Correlation", fontsize=SMALL, pad=3)
    return fig


def _churn_figure(groups: pd.Series, name: str, y_max: float, step: float) -> Figure:
    """Churn rate per group with a 95% interval; red when the whole interval is above average."""
    churn = _raw()["churn"]
    table, overall = stats.churn_by_group(groups, churn), churn.mean()
    fig, ax = _figure(3.05, 2.6, 0.64, 0.06, 0.98, 0.08)
    errors = _interval(table)
    for x, row in enumerate(table.itertuples()):
        color = RED if row.ci_low > overall else BLUE
        if row.small_group:  # white hatch first, then the outline on top
            ax.bar(x, row.churn_rate, 0.66, color=color, edgecolor="white", hatch="////", lw=0)
            color = "none"
        ax.bar(x, row.churn_rate, 0.66, facecolor=color, zorder=2, **EDGE)
        ax.errorbar(x, row.churn_rate, errors[:, [x]], **ERROR_BAR)
        y = row.ci_high + 0.01 * y_max
        if y - 0.01 * y_max < overall < y + 0.085 * y_max:  # keep the average line off the number
            y = overall + 0.015 * y_max
        label = f"{row.churn_rate:.0%}"
        ax.text(x, y, label, ha="center", va="bottom", fontsize=VALUE, weight="bold")
        _count(ax, f"{row.n:,}", (x, 0), (0, -15), ax.get_xaxis_transform(), "center")
    _count(ax, "n =", (0, 0), (-6, -15), "axes fraction", "right")
    ax.axhline(overall, zorder=1, **AVERAGE_LINE)
    ax.set_xticks(range(len(table)), table["group"].astype(str))
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-0.55, len(table) - 0.45), ylim=(0, y_max), ylabel="Churn rate")
    ax.yaxis.set_label_coords(-0.172, 0.5)  # same place in the four figures
    ax.set_xlabel(name, labelpad=14)
    _percent_axis(ax.yaxis, step)
    _churn_legend(fig, overall, bool(table["small_group"].any()))
    return fig


def _count(ax: Axes, text: str, point, shift, coords, ha: str) -> None:
    _note(ax, text, point, shift, coords, ha=ha, va="top", fontsize=SMALL, color=MUTED)


def _churn_legend(fig: Figure, overall: float, has_small_group: bool) -> None:
    handles = [
        Patch(facecolor=RED, label="Above average", **EDGE),
        Patch(facecolor=BLUE, label="Average or below", **EDGE),
        Line2D([], [], label=f"All customers ({overall:.0%})", **AVERAGE_LINE),
    ]
    if has_small_group:
        label = "Under 300 customers"
        handles.append(Patch(facecolor=GREY, edgecolor="white", hatch="////", lw=0, label=label))
    fig.legend(handles=handles, loc="lower center", ncols=2, bbox_to_anchor=(0.53, 0))


def churn_by_age() -> Figure:
    bands = stats.age_band(_raw()["age"]).cat.rename_categories({"<30": "Under 30"})
    return _churn_figure(bands, "Age (years)", 0.7, 0.2)


def churn_by_products() -> Figure:
    return _churn_figure(_raw()["products_number"], "Number of products", 1.15, 0.25)


def churn_by_country() -> Figure:
    return _churn_figure(_raw()["country"], "Country", 0.42, 0.1)


def churn_by_balance() -> Figure:
    bands = pd.Series(stats.balance_band(_raw()["balance"]))
    bands = bands.cat.rename_categories({"Q1 (lowest)": "Q1", "Q4 (highest)": "Q4"})
    return _churn_figure(bands, "Balance (Q1 lowest, Q4 highest)", 0.42, 0.1)


def age_products_heatmap() -> Figure:
    rates, counts = (
        pd.read_csv(EDA_TABLES / f"interaction_age band_by_products_{kind}.csv", index_col=0)
        for kind in ("rate", "n")
    )
    fig, ax = _figure(4.6, 2.7, 0.8, 0.08, 0.46, 0.05)
    ax.imshow(np.ma.masked_invalid(rates), cmap=CHURN_MAP, vmin=0, vmax=1, aspect="auto")
    ax.set_facecolor(COLORS["mid"])  # cells with fewer than 50 customers have no rate
    _heatmap_axes(ax, ["1", "2", "3 or 4"], ["Under 30", *rates.index[1:]])
    ax.set(xlabel="Number of products", ylabel="Age (years)")
    for (row, col), rate in np.ndenumerate(rates.to_numpy()):
        note = f"n = {counts.iat[row, col]:,}"
        if np.isnan(rate):
            text = {"ha": "center", "va": "center", "fontsize": SMALL, "color": MUTED}
            ax.text(col, row, f"too few\n{note}", **text)
        else:
            _cell(ax, col, row, f"{rate:.0%}", note, "white" if rate > 0.8 else INK)
    return fig


def rfm_segments() -> Figure:
    table = pd.read_csv(EDA_TABLES / "churn_by_rfm_segment.csv").sort_values("churn_rate")
    overall = _raw()["churn"].mean()
    fig, ax = _figure(5.0, 2.7, 1.45, 0.2, 0.42, 0.28)
    y = np.arange(len(table))
    ax.barh(y, table["churn_rate"], 0.62, color=BLUE, zorder=2, **EDGE)
    ax.errorbar(table["churn_rate"], y, xerr=_interval(table), fmt="none", **ERROR_BAR)
    for yi, row in zip(y, table.itertuples(), strict=True):
        label = f"{row.churn_rate:.1%}"
        ax.text(row.ci_high + 0.004, yi, label, va="center_baseline", fontsize=VALUE, weight="bold")
    names = [f"{g}\nn = {n:,}" for g, n in zip(table["group"], table["n"], strict=True)]
    ax.set_yticks(y, names, linespacing=1.05)
    ax.tick_params(axis="y", length=0)
    ax.axvline(overall, zorder=3, label=f"All customers ({overall:.1%})", **AVERAGE_LINE)
    ax.set(xlim=(0, 0.3), xlabel="Churn rate")
    _percent_axis(ax.xaxis, 0.05)
    ax.legend(loc="lower center", bbox_to_anchor=(overall / 0.3, 1))
    return fig


def channel_by_type() -> Figure:
    transactions = _generated()["transactions"]
    shares = pd.crosstab(
        transactions["transaction_type"], transactions["channel"], normalize="index"
    )
    types = {
        "cash_withdrawal": "Cash\nwithdrawal",
        "transfer_out": "Transfer",
        "bill_payment": "Bill\npayment",
    }
    channels = {"mobile": (BLUE, "Mobile"), "branch": (RED, "Branch"), "ATM": (LIGHT, "ATM")}
    fig, ax = _figure(3.05, 2.5, 0.78, 0.18, 0.42, 0.32)
    start = np.zeros(len(types))
    for channel, (color, name) in channels.items():
        share = shares.loc[list(types), channel].to_numpy()
        ax.barh(
            range(len(types)),
            share,
            0.6,
            left=start,
            color=color,
            label=name,
            clip_on=False,
            **EDGE,
        )
        text = {"fontsize": VALUE, "weight": "bold", "color": INK if color == LIGHT else "white"}
        for y in np.flatnonzero(share):
            middle = start[y] + share[y] / 2
            ax.text(middle, y, f"{share[y]:.0%}", ha="center", va="center", **text)
        start += share
    ax.set_yticks(range(len(types)), types.values())
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 1), xlabel="Share of transactions")
    _percent_axis(ax.xaxis, 0.25)
    ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.4, 1.01))
    return fig


def monthly_logins() -> Figure:
    activity = _generated()["customer_monthly_activity"]
    members = activity.merge(_raw()[["customer_id", "active_member"]], on="customer_id")
    logins = members.pivot_table(
        index="month_start", columns="active_member", values="app_login_count", aggfunc="mean"
    )
    fig, ax = _figure(3.05, 2.5, 0.5, 0.1, 0.42, 0.32)
    last = len(logins) - 1
    for member, color, name, shift in (
        (1, BLUE, "Active members", 5),
        (0, RED, "Inactive members", -13),
    ):
        values = logins[member].to_numpy()
        ax.plot(values, "o-", color=color, lw=1.6, ms=4, label=name)
        for month in (0, last):
            text = {"ha": "center", "fontsize": VALUE, "weight": "bold", "color": color}
            _note(ax, f"{values[month]:.1f}", (month, values[month]), (0, shift), **text)
    ax.set_xticks(range(len(logins)), [month.strftime("%b") for month in logins.index])
    ax.set(xlim=(-0.4, last + 0.4), ylim=(0, 16))
    ax.set(xlabel="Month of 2025", ylabel="Logins per customer")
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(0.42, 1.01))
    return fig


def factor_effects() -> Figure:
    tests = pd.read_csv(EDA_TABLES / "chi_square_tests.csv").sort_values("cramers_v")
    groups = {"Observed": "Observed profile factors", "Simulated": "Simulated behaviour"}
    tables = [tests[tests["source"] == source] for source in groups]
    fig, axes = plt.subplots(
        2, 1, figsize=(5.2, 3.4), sharex=True, height_ratios=[len(t) for t in tables]
    )
    fig.subplots_adjust(left=0.37, right=0.98, bottom=0.13, top=0.94, hspace=0.21)
    for ax, table, title in zip(axes, tables, groups.values(), strict=True):
        y = range(len(table))
        colors = np.where(table["significant"], BLUE, "white")
        ax.barh(y, table["cramers_v"], 0.66, color=colors, **EDGE)
        for yi, value in zip(y, table["cramers_v"], strict=True):
            label = f"{value:.3f}"
            ax.text(value + 0.006, yi, label, va="center_baseline", fontsize=SMALL, weight="bold")
        ax.set_yticks(y, table["dimension"].map(_short_dimension))
        ax.set_ylim(-0.6, len(table) - 0.4)
        ax.tick_params(axis="y", length=0)
        text = {"ha": "right", "fontsize": BODY, "weight": "bold"}
        _note(ax, title, (0, 1), (-4, 3), "axes fraction", **text)
    axes[0].spines["bottom"].set_visible(False)
    axes[0].tick_params(axis="x", length=0)
    axes[1].set(xlim=(0, 0.45), xlabel="Cramer's V (0 means no link with churn)")
    axes[1].xaxis.set_major_locator(MultipleLocator(0.1))
    handles = [
        Patch(facecolor=BLUE, label="Significant", **EDGE),
        Patch(facecolor="white", label="Not significant", **EDGE),
    ]
    axes[1].legend(handles=handles, loc="center right")
    return fig


def _short_dimension(name: str) -> str:
    """Factor name without the grouping note, which belongs in the caption."""
    renamed = {"Age band": "Age", "Membership": "Active member"}
    return renamed.get(name, name.split(" (")[0].removesuffix(" band"))


# ---------------------------------------------------------------- churn model
def precision_recall() -> Figure:
    models = {
        "xgboost": (BLUE, "XGBoost"),
        "random_forest": (RED, "Random forest"),
        "logistic_regression": (LIGHT, "Logistic regression"),
    }
    fig, ax = _figure(3.05, 2.8, 0.6, 0.2, 0.42, 0.64)
    for order, (model, (color, name)) in enumerate(models.items()):
        churn, score = scored_test_customers(model)
        precision, recall, _ = precision_recall_curve(churn, score)
        label = f"{name}: {average_precision_score(churn, score):.3f}"
        ax.plot(recall, precision, color=color, lw=1.4, label=label, zorder=4 - order)
        if model == "xgboost":
            _operating_point(ax, churn, score >= CHOSEN_THRESHOLD)
    ax.axhline(churn.mean(), label=f"Churn rate: {churn.mean():.3f}", **AVERAGE_LINE)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    for axis in (ax.xaxis, ax.yaxis):
        _percent_axis(axis, 0.25)
    handles, labels = ax.get_legend_handles_labels()
    layout = {"loc": "upper center", "ncols": 2, "columnspacing": 0.8, "title": "PR-AUC"}
    fig.legend(handles, labels, title_fontproperties={"size": SMALL, "weight": "bold"}, **layout)
    return fig


def _operating_point(ax: Axes, churn: pd.Series, flagged: pd.Series) -> None:
    point = (churn[flagged].sum() / churn.sum(), churn[flagged].mean())
    ax.plot(*point, "o", color=BLUE, ms=6, zorder=6, **MARKER)
    label = f"Threshold\n{CHOSEN_THRESHOLD:.2f}"
    _note(ax, label, point, (-6, -4), ha="right", va="top", fontsize=SMALL, weight="bold")


def net_value() -> Figure:
    curves = net_value_curves()
    fig, ax = _figure(3.05, 2.8, 0.6, 0.15, 0.42, 0.42)
    for split, color, size in (("validation", BLUE, 9), ("test", RED, 5)):
        curve = curves[split][curves[split]["threshold"] <= 0.8]
        value = curve["net_value_eur"] / 1000
        at_chosen = value[np.isclose(curve["threshold"], CHOSEN_THRESHOLD)].iloc[0]
        label = f"{split.capitalize()} customers ({at_chosen:.0f} at {CHOSEN_THRESHOLD:.2f})"
        ax.plot(curve["threshold"], value, color=color, lw=1.6, label=label)
        ax.plot(CHOSEN_THRESHOLD, at_chosen, "o", color=color, ms=size, zorder=5, **MARKER)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(CHOSEN_THRESHOLD, zorder=1, **AVERAGE_LINE)
    label = f"Chosen: {CHOSEN_THRESHOLD:.2f}"
    ax.text(CHOSEN_THRESHOLD + 0.02, 25, label, fontsize=SMALL, weight="bold", va="center")
    ax.set(xlim=(0, 0.8), xlabel="Threshold", ylabel="Net value (thousand EUR)")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.55, 1))
    return fig


def shap_importance() -> Figure:
    explanation = json.loads((CLASSIFICATION / "model_explanation.json").read_text("utf-8"))
    table = pd.DataFrame(explanation["global_importance"]).sort_values("mean_abs_shap")
    fig, ax = _figure(4.8, 2.7, 1.3, 0.1, 0.42, 0.06)
    y = range(len(table))
    ax.barh(y, table["mean_abs_shap"], 0.66, color=BLUE, **EDGE)
    for yi, value in zip(y, table["mean_abs_shap"], strict=True):
        ax.text(
            value + 0.012, yi, f"{value:.2f}", va="center_baseline", fontsize=BODY, weight="bold"
        )
    ax.set_yticks(y, table["feature"].map(FACTOR_NAMES))
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 1), ylim=(-0.6, len(table) - 0.4))
    ax.set_xlabel("Mean absolute SHAP value (log-odds of churn)")
    return fig


# ---------------------------------------------------------------- personas
def persona_profiles() -> Figure:
    table = pd.read_csv(REPORTS / "segmentation" / "persona_summary.csv").set_index("persona")
    table = table.loc[list(PERSONA_LABELS)]
    panels = [
        ("Transactions\nin 90 days", table["frequency_90d"], "{:.0f}", 30),
        ("Spending in 90 days\n(EUR)", table["monetary_90d_cents"] / 100, "{:,.0f}", 3000),
        ("App logins\nin 3 months", table["logins_3m"], "{:.0f}", 30),
        ("Complaints\nin 3 months", table["complaints_3m"], "{:.2f}", 0.5),
    ]
    fig, axes = _panels(4, 6.3, 2.2, 1.12, 0.1, 0.58, 0.08, 0.2, sharey=True)
    for ax, (name, values, form, step) in zip(axes, panels, strict=True):
        ax.barh(range(3), values, 0.56, color=BLUE, **EDGE)
        for y, value in enumerate(values):
            x = value + 0.04 * values.max()
            ax.text(x, y, form.format(value), va="center_baseline", fontsize=VALUE, weight="bold")
        ax.set(xlim=(0, 1.45 * values.max()), xlabel=name)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_major_formatter("{x:,.1f}" if step < 1 else "{x:,.0f}")
        ax.tick_params(axis="y", length=0)
    names = [f"{PERSONA_LABELS[p]}\nn = {n:,}" for p, n in table["total_customers"].items()]
    axes[0].set_yticks(range(3), names, linespacing=1.1)
    axes[0].invert_yaxis()
    return fig


def persona_risk() -> Figure:
    table = pd.read_csv(REPORTS / "strategy" / "persona_risk_matrix.csv")
    cells = table.set_index(["persona", "risk_band"])
    bands = {
        "low": "Low\n(score below 0.10)",
        "medium": "Medium\n(0.10 to 0.20)",
        "high": "High\n(0.20 or more)",
    }
    rates = cells["churn_rate"].unstack().loc[list(PERSONA_LABELS), list(bands)]
    fig, ax = _figure(5.2, 2.5, 1.12, 0.08, 0.6, 0.05)
    ax.imshow(rates, cmap=CHURN_MAP, vmin=0, vmax=1, aspect="auto")
    _heatmap_axes(ax, list(bands.values()), list(PERSONA_LABELS.values()))
    ax.set_xlabel("Risk band")
    for (row, col), rate in np.ndenumerate(rates.to_numpy()):
        cell = cells.loc[(rates.index[row], rates.columns[col])]
        note = f"n = {cell['customers']} ({cell['ci_low']:.0%} to {cell['ci_high']:.0%})"
        _cell(ax, col, row, f"{rate:.0%}", note, INK)
    return fig


# ---------------------------------------------------------------- app and monitoring
def app_screenshot() -> Image.Image:
    with Image.open(SCREENSHOT) as image:
        return image.convert("RGB").crop(SCREENSHOT_BOX)


def drift_psi() -> Figure:
    """PSI of the churn-model inputs, the churn score and every other column above 0.10."""
    table = pd.read_csv(MONITORING / "drift_summary.csv")
    psi = table.pivot(index="feature", columns="batch_id", values="psi")[list(BATCH_LABELS)]
    used_by = table.drop_duplicates("feature").set_index("feature")["used_by"]
    rows = [c for c in FACTOR_NAMES if used_by.get(c) == "churn model"]
    inputs = len(rows)
    rows.append("churn_probability")
    rows += [c for c in psi.index if c not in rows and (psi.loc[c] >= 0.1).any()]
    psi = psi.loc[rows]

    limits = [
        (0.0, "white", INK, "Below 0.10: OK"),
        (0.1, PALE_RED, INK, "0.10 to 0.25: alert"),
        (0.25, RED, "white", "0.25 or more: retrain"),
    ]
    fig, ax = _figure(5.4, 3.3, 1.45, 0.08, 0.32, 0.38)
    for (row, col), value in np.ndenumerate(psi.to_numpy()):
        _, face, text_color, _ = [limit for limit in limits if value >= limit[0]][-1]
        ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, fc=face, ec=GREY, lw=0.5))
        weight = "bold" if value >= 0.1 else "normal"
        style = {"fontsize": BODY, "weight": weight, "color": text_color}
        ax.text(col, row, f"{value:.2f}", ha="center", va="center_baseline", **style)
    ax.set(xlim=(-0.5, psi.shape[1] - 0.5), ylim=(len(psi) - 0.5, -0.5))
    ax.set_xticks(range(psi.shape[1]), BATCH_LABELS.values())
    ax.set_yticks(range(len(psi)), [FACTOR_NAMES[c] for c in psi.index])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.axhline(inputs - 0.5, color=INK, lw=1.4)  # model inputs above, score and logins below
    handles = [Patch(facecolor=f, edgecolor=GREY, lw=0.5, label=t) for _, f, _, t in limits]
    fig.legend(handles=handles, loc="lower center", ncols=3, bbox_to_anchor=(0.6, 0.01))
    return fig


def performance_by_batch() -> Figure:
    table = pd.read_csv(MONITORING / "batch_performance.csv").set_index("batch_id")
    limits = pd.read_csv(MONITORING / "performance_limits.csv").set_index("metric")
    fig, axes = _panels(2, 6.3, 2.4, 0.55, 0.74, 0.55, 0.22, 1.37)
    panels = [("roc_auc", "ROC-AUC", (0.81, 0.89), 0.02), ("f1", "F1", (0.4, 0.65), 0.05)]
    for ax, letter, (metric, name, y_range, step) in zip(axes, "ab", panels, strict=True):
        alert, retrain = limits.loc[metric, ["alert_below", "retrain_below"]]
        for limit, text, dash, va in (
            (alert, "Alert", (0, (4, 3)), "bottom"),
            (retrain, "Retrain", "-", "top"),
        ):
            ax.axhline(limit, color=INK, lw=1.0, ls=dash, zorder=1)
            coords = ax.get_yaxis_transform()
            _note(ax, f"{text} {limit:.3f}", (1, limit), (3, 0), coords, va=va, fontsize=SMALL)
        for x, value in enumerate(table.loc[list(BATCH_LABELS), metric]):
            color = RED if value < retrain else PALE_RED if value < alert else BLUE
            ax.plot(x, value, "o", color=color, ms=7, zorder=3, **MARKER)
            between = retrain <= value < alert  # beside the dot, off the two lines
            place = {"ha": "right", "va": "center_baseline"} if between else {"ha": "center"}
            shift = (-6, 0) if between else (0, 6)
            text = {"fontsize": VALUE, "weight": "bold", **place}
            _note(ax, f"{value:.3f}", (x, value), shift, **text)
        ax.set_xticks(range(4), [label.replace(" ", "\n") for label in BATCH_LABELS.values()])
        ax.tick_params(axis="x", length=0)
        ax.set(xlim=(-0.5, 3.5), ylim=y_range, ylabel=name)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        _panel_label(ax, letter)
    return fig


FIGURES = {
    "01_pipeline": pipeline,
    "02_age_balance_distribution": age_balance_distribution,
    "03_correlation": correlation,
    "04_churn_by_age": churn_by_age,
    "05_churn_by_products": churn_by_products,
    "06_churn_by_country": churn_by_country,
    "07_churn_by_balance": churn_by_balance,
    "08_age_products_heatmap": age_products_heatmap,
    "09_rfm_segments": rfm_segments,
    "10_channel_by_type": channel_by_type,
    "11_monthly_logins": monthly_logins,
    "12_factor_effects": factor_effects,
    "13_precision_recall": precision_recall,
    "14_net_value": net_value,
    "15_shap_importance": shap_importance,
    "16_persona_profiles": persona_profiles,
    "17_persona_risk": persona_risk,
    "18_architecture": architecture,
    "20_drift_psi": drift_psi,
    "21_performance_by_batch": performance_by_batch,
    "22_kpi_tree": kpi_tree,
}


def main(numbers: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in FIGURES.items():
        if numbers and name[:2] not in numbers:
            continue
        with mpl.rc_context(STYLE):
            fig = build()
            for suffix in ("png", "pdf"):
                fig.savefig(OUT_DIR / f"{name}.{suffix}", dpi=300)
            plt.close(fig)
        print(f"Wrote {name}.png and .pdf")
    if not numbers or "19" in numbers:
        app_screenshot().save(OUT_DIR / "19_app_screenshot.png", dpi=(200, 200))
        print("Wrote 19_app_screenshot.png")


if __name__ == "__main__":
    main(sys.argv[1:])
