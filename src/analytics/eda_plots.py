"""One function per EDA chart. Each returns a matplotlib Figure.

Conventions (see docs/business/kpi_definitions.md and the dataviz rules):
- every figure carries a provenance subtitle: the data origin tag and the row count;
- titles state the finding and are computed from the data, never typed;
- churn-rate bars show group size (n) and a 95% Wilson interval; small groups are hatched;
- one hue for magnitude, two hues only for retained/churned or observed/second series.
"""

from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from analytics import eda_stats as stats  # noqa: E402
from analytics.config import COLORS, OBSERVED, SIMULATED  # noqa: E402

MIXED = f"{SIMULATED} behaviour × {OBSERVED} churn label"
ESTIMATED = "Estimated (business assumptions, not observed)"
FOOTER_ATTR = "provenance"

mpl.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.edgecolor": COLORS["neutral"],
        "axes.labelcolor": COLORS["ink_muted"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": COLORS["ink_muted"],
        "ytick.color": COLORS["ink_muted"],
        "text.color": COLORS["ink"],
        "legend.frameon": False,
    }
)

pct = PercentFormatter(1.0, decimals=0)


def _finish(fig: Figure, title: str, tag: str, n: int) -> Figure:
    """Descriptive title, a one-line provenance subtitle (data origin and row count), layout."""
    height = fig.get_figheight()
    fig.text(
        0.01,
        1 - 0.12 / height,
        title,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color=COLORS["ink"],
    )
    subtitle = f"{tag} · n = {n:,}"
    fig.text(
        0.01,
        1 - 0.46 / height,
        subtitle,
        ha="left",
        va="top",
        fontsize=9,
        color=COLORS["ink_muted"],
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / height))
    setattr(fig, FOOTER_ATTR, {"tag": tag, "n": n, "title": title, "subtitle": subtitle})
    return fig


def _no_grid_x(ax) -> None:
    ax.grid(axis="x", visible=False)


# ---------------------------------------------------------------- churn-rate bars
def _err(rates: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Asymmetric CI half-widths; clipped at 0 against floating-point noise at 0% / 100%."""
    return np.clip(np.vstack([rates - table["ci_low"], table["ci_high"] - rates]), 0, None)


def _churn_bars(ax, table: pd.DataFrame, overall: float, title: str, rotate: int = 0) -> None:
    x = np.arange(len(table))
    rates = table["churn_rate"].to_numpy()
    bars = ax.bar(x, rates, width=0.62, color=COLORS["primary"], zorder=2)
    for bar, small in zip(bars, table["small_group"], strict=True):
        if small:
            bar.set_alpha(0.45)
            bar.set_hatch("///")
            bar.set_edgecolor(COLORS["primary"])
    err = _err(rates, table)
    ax.errorbar(
        x,
        rates,
        yerr=err,
        fmt="none",
        ecolor=COLORS["ink_muted"],
        elinewidth=1,
        capsize=3,
        zorder=3,
    )
    for xi, r, hi in zip(x, rates, table["ci_high"], strict=True):
        ax.text(
            xi, hi + 0.012, f"{r:.0%}", ha="center", va="bottom", fontsize=9, color=COLORS["ink"]
        )
    ax.axhline(overall, color=COLORS["ink_muted"], linestyle="--", linewidth=1, zorder=1)
    crowded = len(table) > 6  # many bars: drop the "n=" prefix and shrink labels so they fit
    prefix = "" if crowded else "n="
    ax.set_xticks(
        x,
        [f"{g}\n{prefix}{n:,}" for g, n in zip(table["group"], table["n"], strict=True)],
        rotation=rotate,
        fontsize=8 if crowded else None,
    )
    ax.yaxis.set_major_formatter(pct)
    ax.set_ylim(0, min(1.08, max(table["ci_high"].max() + 0.1, overall + 0.1)))
    ax.set_title(title)
    _no_grid_x(ax)


def churn_panel(
    tables: dict[str, pd.DataFrame],
    overall: float,
    n: int,
    title: str,
    ncols: int = 2,
    tag: str = OBSERVED,
) -> Figure:
    """Grid of churn-rate bar charts, one per dimension; the legend explains the markings."""
    nrows = int(np.ceil(len(tables) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.8 * nrows + 0.4), squeeze=False)
    for ax, (name, table) in zip(axes.flat, tables.items(), strict=False):
        _churn_bars(ax, table, overall, name)
    for ax in list(axes.flat)[len(tables) :]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel("Churn rate")
    handles = [
        plt.Line2D(
            [0], [0], color=COLORS["ink_muted"], linestyle="--", label=f"Overall {overall:.1%}"
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=COLORS["primary"],
            alpha=0.45,
            hatch="///",
            edgecolor=COLORS["primary"],
            label=f"Fewer than {stats.SMALL_GROUP} customers",
        ),
        plt.Line2D([0], [0], color=COLORS["ink_muted"], marker="_", markersize=9, label="95% CI"),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        ncol=3,
        fontsize=8.5,
        bbox_to_anchor=(0.995, 1 - 0.36 / fig.get_figheight()),
    )
    return _finish(fig, title, tag, n)


def churn_panel_mixed(
    tables: dict[str, pd.DataFrame], overall: float, n: int, title: str, ncols: int = 2
) -> Figure:
    """Same panel for simulated behaviour groups joined to the observed churn label."""
    return churn_panel(tables, overall, n, title, ncols, tag=MIXED)


# ---------------------------------------------------------------- observed profile charts
def numeric_distributions(raw: pd.DataFrame) -> Figure:
    cols = ["age", "credit_score", "balance", "estimated_salary", "tenure", "products_number"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, cols, strict=True):
        discrete = raw[col].nunique() <= 12
        if discrete:
            counts = raw[col].value_counts().sort_index()
            ax.bar(
                counts.index.astype(str),
                counts.to_numpy(),
                color=COLORS["primary"],
                width=0.7,
                zorder=2,
            )
        else:
            ax.hist(raw[col], bins=40, color=COLORS["primary"], zorder=2)
        ax.set_title(col.replace("_", " "))
        ax.set_ylabel("Customers")
        _no_grid_x(ax)
    zero = (raw["balance"] == 0).mean()
    axes[0, 2].annotate(
        f"{zero:.0%} of customers\nhave a zero balance",
        xy=(0, 0),
        xytext=(0.35, 0.8),
        textcoords="axes fraction",
        fontsize=9,
        color=COLORS["ink_muted"],
    )
    return _finish(fig, "Distributions of customer profile variables", OBSERVED, len(raw))


def outlier_boxplots(raw: pd.DataFrame, outliers: pd.DataFrame) -> Figure:
    cols = ["age", "credit_score", "balance", "estimated_salary"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 5))
    counts = outliers.set_index("column")
    for ax, col in zip(axes, cols, strict=True):
        groups = [raw.loc[raw["churn"] == 0, col], raw.loc[raw["churn"] == 1, col]]
        box = ax.boxplot(
            groups,
            tick_labels=["Retained", "Churned"],
            patch_artist=True,
            widths=0.5,
            flierprops={
                "marker": "o",
                "markersize": 3,
                "markerfacecolor": COLORS["neutral"],
                "markeredgewidth": 0,
            },
            medianprops={"color": COLORS["ink"]},
        )
        for patch, color in zip(
            box["boxes"], (COLORS["primary"], COLORS["secondary"]), strict=True
        ):
            patch.set(facecolor=color, alpha=0.8, edgecolor=color)
        k, share = int(counts.loc[col, "outliers"]), counts.loc[col, "outlier_share"]
        ax.set_title(col.replace("_", " "))
        ax.set_xlabel(f"{k:,} IQR outliers ({share:.1%})")
        _no_grid_x(ax)
    return _finish(
        fig, "Profile variables by churn outcome, with IQR outlier counts", OBSERVED, len(raw)
    )


def correlation_heatmap(corr: pd.DataFrame, n: int, tag: str, title: str) -> Figure:
    cmap = LinearSegmentedColormap.from_list(
        "div", [COLORS["primary"], COLORS["mid"], COLORS["negative"]]
    )
    size = max(6, 0.75 * len(corr))
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(v) > 0.6 else COLORS["ink"],
            )
    fig.colorbar(im, ax=ax, shrink=0.7, label="Correlation")
    return _finish(fig, title, tag, n)


# ---------------------------------------------------------------- simulated behaviour charts
def rfm_distributions(features: pd.DataFrame) -> Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    rec = features["recency_days"].dropna()
    axes[0].hist(rec.clip(upper=30), bins=30, color=COLORS["primary"], zorder=2)
    axes[0].set_title("Recency (days since last transaction)")
    axes[0].set_xlabel(
        f"Days (values above 30 shown at 30; {len(features) - len(rec)} customers with no transaction excluded)"
    )
    axes[1].hist(features["frequency_90d"], bins=40, color=COLORS["primary"], zorder=2)
    axes[1].set_title("Frequency (transactions, last 90 days)")
    axes[1].set_xlabel("Transactions")
    axes[2].hist(features["monetary_90d_cents"] / 100, bins=40, color=COLORS["primary"], zorder=2)
    axes[2].set_title("Monetary (EUR out, last 90 days)")
    axes[2].set_xlabel("EUR")
    for ax in axes:
        ax.set_ylabel("Customers")
        _no_grid_x(ax)
    axes[0].annotate(
        f"median {rec.median():.0f} days", xy=(0.55, 0.85), xycoords="axes fraction", fontsize=9
    )
    axes[1].annotate(
        f"median {features['frequency_90d'].median():.0f}",
        xy=(0.6, 0.85),
        xycoords="axes fraction",
        fontsize=9,
    )
    axes[2].annotate(
        f"median EUR {features['monetary_90d_cents'].median() / 100:,.0f}",
        xy=(0.5, 0.85),
        xycoords="axes fraction",
        fontsize=9,
    )
    return _finish(
        fig, "Distributions of recency, frequency and monetary value", SIMULATED, len(features)
    )


def rfm_segments(table: pd.DataFrame, overall: float, n: int) -> Figure:
    order = table.sort_values("n", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    y = np.arange(len(order))
    ax1.barh(y, order["n"], color=COLORS["primary"], height=0.6, zorder=2)
    for yi, v in zip(y, order["n"], strict=True):
        ax1.text(v + 30, yi, f"{v:,} ({v / n:.0%})", va="center", fontsize=9)
    ax1.set_yticks(y, order["group"])
    ax1.set_xlim(0, order["n"].max() * 1.25)
    ax1.set_title("Segment size (customers)")
    rates = order["churn_rate"].to_numpy()
    ax2.barh(y, rates, color=COLORS["primary"], height=0.6, zorder=2)
    err = _err(rates, order)
    ax2.errorbar(
        rates,
        y,
        xerr=err,
        fmt="none",
        ecolor=COLORS["ink_muted"],
        capsize=3,
        elinewidth=1,
        zorder=3,
    )
    for yi, r, hi in zip(y, rates, order["ci_high"], strict=True):
        ax2.text(hi + 0.005, yi, f"{r:.1%}", va="center", fontsize=9)
    ax2.axvline(
        overall,
        color=COLORS["ink_muted"],
        linestyle="--",
        linewidth=1,
        label=f"Overall {overall:.1%}",
    )
    ax2.legend(loc="lower right")
    ax2.xaxis.set_major_formatter(pct)
    ax2.set_xlim(0, 0.35)
    ax2.set_title("Churn rate by RFM segment (whiskers: 95% CI)")
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    return _finish(fig, "Size and churn rate of RFM segments", MIXED, n)


def behaviour_correlation(corr: pd.DataFrame, n: int) -> Figure:
    corr = corr.sort_values(corr.columns[0])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(corr))
    ax.barh(y, corr.iloc[:, 0], color=COLORS["primary"], height=0.6, zorder=2)
    ax.set_yticks(y, corr.index)
    ax.axvline(0, color=COLORS["ink_muted"], linewidth=1)
    ax.set_xlim(-0.3, 0.3)
    ax.set_xlabel("Spearman correlation with churn")
    for yi, v in zip(y, corr.iloc[:, 0], strict=True):
        ax.text(
            v + (0.008 if v >= 0 else -0.008),
            yi,
            f"{v:+.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8,
        )
    ax.grid(axis="y", visible=False)
    return _finish(
        fig, "Spearman correlation between simulated behaviour features and churn", MIXED, n
    )


def channel_mix(transactions: pd.DataFrame) -> Figure:
    shares = pd.crosstab(
        transactions["transaction_type"], transactions["channel"], normalize="index"
    )
    shares = shares[["mobile", "branch", "ATM"]]
    colors = [COLORS["primary"], COLORS["secondary"], COLORS["tertiary"]]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    left = np.zeros(len(shares))
    for channel, color in zip(shares.columns, colors, strict=True):
        ax.barh(
            shares.index,
            shares[channel],
            left=left,
            color=color,
            height=0.55,
            label=channel,
            edgecolor="white",
            linewidth=2,
            zorder=2,
        )
        for i, (lft, v) in enumerate(zip(left, shares[channel], strict=True)):
            if v > 0.06:
                ax.text(
                    lft + v / 2,
                    i,
                    f"{v:.0%}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        left += shares[channel].to_numpy()
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlim(0, 1)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(False)
    return _finish(fig, "Channel mix by transaction type", SIMULATED, len(transactions))


def monthly_trends(transactions: pd.DataFrame, activity: pd.DataFrame) -> Figure:
    tx = transactions.groupby(
        transactions["transaction_date"].dt.to_period("M").dt.to_timestamp()
    ).size()
    act = activity.groupby("month_start")[["app_login_count", "complaint_count"]].sum()
    series = [
        ("Transactions per month", tx),
        ("App logins per month", act["app_login_count"]),
        ("Complaints per month", act["complaint_count"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, (name, s) in zip(axes, series, strict=True):
        ax.plot(
            s.index, s.to_numpy(), color=COLORS["primary"], linewidth=2, marker="o", markersize=5
        )
        ax.set_ylim(0, s.max() * 1.15)
        ax.set_title(name)
        ax.set_xticks(s.index, [d.strftime("%b") for d in s.index])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    return _finish(
        fig,
        "Monthly transactions, app logins and complaints, January to June 2025",
        SIMULATED,
        len(transactions),
    )


def activity_by_membership(customer: pd.DataFrame, activity: pd.DataFrame) -> Figure:
    member = customer[["customer_id", "active_member"]]
    per_month = (
        activity.merge(member, on="customer_id").groupby("active_member")["app_login_count"].mean()
    )
    freq = customer.groupby("active_member")["frequency_90d"].mean() / 3
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    labels = ["Inactive", "Active"]
    for ax, values, name in (
        (axes[0], freq, "Transactions per month"),
        (axes[1], per_month, "App logins per month"),
    ):
        bars = ax.bar(
            labels, values.sort_index().to_numpy(), color=COLORS["primary"], width=0.55, zorder=2
        )
        for b, v in zip(bars, values.sort_index(), strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=10
            )
        ax.set_title(f"{name} (mean per customer)")
        ax.set_ylim(0, values.max() * 1.2)
        _no_grid_x(ax)
    return _finish(fig, "Average monthly activity by membership status", SIMULATED, len(customer))


def clv_distribution(clv_eur: pd.Series, n: int) -> Figure:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(clv_eur, bins=50, color=COLORS["primary"], zorder=2)
    ax.axvline(clv_eur.median(), color=COLORS["ink_muted"], linestyle="--", linewidth=1)
    ax.annotate(
        f"median EUR {clv_eur.median():,.0f}",
        xy=(clv_eur.median(), ax.get_ylim()[1] * 0.9),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=9,
    )
    ax.set_xlabel("Estimated customer lifetime value (EUR)")
    ax.set_ylabel("Customers")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    _no_grid_x(ax)
    return _finish(
        fig, "Distribution of estimated customer lifetime value (base assumptions)", ESTIMATED, n
    )


def interaction_heatmaps(crosstabs: dict[str, dict[str, pd.DataFrame]], overall: float, n: int):
    """Churn rate by pairs of dimensions. Each cell: rate on top, group size below.

    Cells with too few customers are left blank (hatched grey) instead of showing a noisy rate.
    """
    cmap = LinearSegmentedColormap.from_list("seq", ["#EAF3FF", "#7FB2F0", "#0B4DB0"])
    fig, axes = plt.subplots(1, len(crosstabs), figsize=(5.6 * len(crosstabs), 4.6))
    vmax = max(np.nanmax(c["rate"].to_numpy()) for c in crosstabs.values())
    for ax, (title, ct) in zip(np.atleast_1d(axes), crosstabs.items(), strict=True):
        rate = ct["rate"].to_numpy(dtype=float)
        ax.imshow(np.ma.masked_invalid(rate), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_facecolor("#EFEFEF")
        ax.set_xticks(range(rate.shape[1]), [str(c) for c in ct["rate"].columns])
        ax.set_yticks(range(rate.shape[0]), [str(r) for r in ct["rate"].index])
        ax.grid(False)
        for i in range(rate.shape[0]):
            for j in range(rate.shape[1]):
                count = int(ct["n"].iat[i, j])
                if np.isnan(rate[i, j]):
                    ax.text(
                        j,
                        i,
                        f"n={count}\n(too few)",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color=COLORS["ink_muted"],
                    )
                else:
                    dark = rate[i, j] > 0.6 * vmax
                    ax.text(
                        j,
                        i,
                        f"{rate[i, j]:.0%}\nn={count:,}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if dark else COLORS["ink"],
                    )
        ax.set_title(title)
    return _finish(fig, "Churn rate by combinations of customer attributes", OBSERVED, n)


def chi_square_effects(tests: pd.DataFrame, n: int) -> Figure:
    """Effect size (Cramér's V) of each dimension vs churn, with Holm-adjusted significance."""
    t = tests.sort_values("cramers_v")
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(t) + 1.8))
    y = np.arange(len(t))
    colors = [COLORS["primary"] if s == "Observed" else COLORS["secondary"] for s in t["source"]]
    ax.barh(y, t["cramers_v"], color=colors, height=0.62, zorder=2)
    ax.set_yticks(y, t["dimension"])
    xmax = max(0.35, float(t["cramers_v"].max()) * 1.25)
    for yi, (v, p, sig) in enumerate(
        zip(t["cramers_v"], t["p_holm"], t["significant"], strict=True)
    ):
        label = f"V={v:.3f}  " + (
            "p<0.001" if p < 0.001 else f"p={p:.3f}" if sig else "not significant"
        )
        ax.text(v + xmax * 0.012, yi, label, va="center", fontsize=8.5, color=COLORS["ink"])
    ax.set_xlim(0, xmax * 1.45)
    ax.set_xlabel(
        "Cramér's V (0 = no association); chi-square test of independence, Holm-adjusted p-values"
    )
    ax.grid(axis="y", visible=False)
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=COLORS["primary"], label=OBSERVED),
            plt.Rectangle((0, 0), 1, 1, color=COLORS["secondary"], label=SIMULATED),
        ],
        loc="lower right",
    )
    return _finish(fig, "Strength of association between each factor and churn", MIXED, n)
