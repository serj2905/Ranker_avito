"""Static figures for notebooks/02_research.ipynb."""

import matplotlib.pyplot as plt
import numpy as np


INK, MUTED, GRID = "#142f48", "#506781", "#e0e8ee"
TEAL, BLUE = "#00796f", "#4167a0"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.titleweight": "bold",
    "axes.titlepad": 15,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.bottom": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "ytick.major.pad": 8,
}


def _number(value, spec):
    return format(value, spec).replace(",", " ").replace(".", ",")


def _bars(ax, series, limit, spec, color):
    bars = ax.barh(series.index, series.values, height=0.56, color=color)
    labels = [_number(v, spec) for v in series]
    ax.bar_label(bars, labels=labels, padding=5, size=10, weight="bold")
    ax.set(xlim=(0, limit), xticks=[])
    ax.invert_yaxis()


@plt.rc_context(STYLE)
def days(ndcg, hits):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.85), layout="constrained")
    for ax, table, title, spec in zip(
        axes, [ndcg, hits], ["NDCG@10", "Контакты в топ-10"], [".4f", "d"]
    ):
        ax.set_title(title, loc="left", pad=28)
        y = np.arange(len(table))
        ax.hlines(y, table["pCTR"], table["Ансамбль"], color=GRID, lw=4)
        for col, color, offset, align in [
            ("pCTR", BLUE, -9, "right"),
            ("Ансамбль", TEAL, 9, "left"),
        ]:
            ax.scatter(table[col], y, color=color, s=60, zorder=3)
            for i, value in enumerate(table[col]):
                ax.annotate(
                    _number(value, spec),
                    (value, i),
                    xytext=(offset, 0),
                    textcoords="offset points",
                    ha=align,
                    va="center",
                    color=color,
                    weight="bold",
                )
            ax.text(
                0 if offset < 0 else 1,
                1.02,
                col,
                transform=ax.transAxes,
                color=color,
                ha="left" if offset < 0 else "right",
                weight="bold",
            )
        ax.set_yticks(y, [f"День {d}" for d in table.index])
        ax.set(xticks=[], ylim=(len(y) - 0.55, -0.45))
        ax.margins(x=0.38)
    fig.get_layout_engine().set(wspace=0.12)
    plt.show()


@plt.rc_context(STYLE)
def feature_groups(importance):
    fig, ax = plt.subplots(figsize=(9.5, 3.15), layout="constrained")
    ax.set_title("CatBoost   /   Доля важности группы", loc="left")
    _bars(ax, importance / 100, 0.31, ".2%", BLUE)
    plt.show()


@plt.rc_context(STYLE)
def pruning(steps, inputs, last_interval):
    fig = plt.figure(figsize=(9.5, 4.65), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[3, 0.8])
    left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    left.set_title("NDCG@10 по этапам отбора", loc="left")
    x = np.arange(len(steps))
    left.plot(x, steps, color=TEAL, marker="o", ms=8, lw=2)
    for i, value in enumerate(steps):
        left.annotate(
            _number(value, ".6f"),
            (i, value),
            xytext=(0, 18 if i else -19),
            textcoords="offset points",
            ha="center",
            color=TEAL,
            weight="bold",
        )
    left.set_xticks(x, steps.index)
    left.set(yticks=[], ylim=(steps.min() - 0.0008, steps.max() + 0.0008))
    left.margins(x=0.18)
    right.set_title("Число входов модели", loc="left")
    bars = right.barh(inputs.index, inputs.before, color=GRID, height=0.48)
    right.barh(inputs.index, inputs.after, color=BLUE, height=0.48)
    labels = [f"{a} → {b}" for a, b in zip(inputs.before, inputs.after)]
    right.bar_label(bars, labels=labels, padding=6, weight="bold")
    right.invert_yaxis()
    right.set(xticks=[], xlim=(0, 235))
    last = fig.add_subplot(grid[1, :])
    last.set_title("Последний шаг   /   Изменение NDCG@10 и парный 95%-й интервал", loc="left")
    low, high = last_interval
    change = steps.iloc[-1] - steps.iloc[-2]
    last.axvline(0, color=MUTED, lw=1.2)
    last.hlines(0, low, high, color=TEAL, lw=2)
    last.scatter(change, 0, color=TEAL, s=60, zorder=3)
    last.scatter([low, high], [0, 0], color=TEAL, marker="|", s=120)
    last.set_xticks(
        [low, 0, change, high], [_number(v, "+.6f") if v else "0" for v in [low, 0, change, high]]
    )
    last.set(yticks=[], xmargin=0.07)
    fig.get_layout_engine().set(wspace=0.10, hspace=0.12)
    plt.show()


@plt.rc_context(STYLE)
def intervals(estimates):
    fig, ax = plt.subplots(figsize=(9.5, 3.55), layout="constrained")
    ax.set_title("Разница NDCG@10 между ансамблем и pCTR   /   95%-е интервалы", loc="left")
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.grid(axis="x", color=GRID)
    ax.axhline(0.5, color=GRID, lw=1)
    for i, row in enumerate(estimates.itertuples()):
        color = TEAL if i == 0 else BLUE
        ax.hlines(i, row.low, row.high, color=color, lw=2)
        ax.scatter(row.delta, i, color=color, s=54, zorder=3)
        ax.text(
            0.088, i, _number(row.delta, "+.4f"), ha="left", va="center", weight="bold", color=color
        )
        ax.text(0.111, i, _number(row.n, ",d"), ha="right", va="center")
    for x, title, align in [(0.088, "Δ NDCG", "left"), (0.111, "Выдач", "right")]:
        ax.text(x, -0.75, title, ha=align, va="center", size=9, color=MUTED)
    ax.set_yticks(range(len(estimates)), estimates.index)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08], ["0", "+0,02", "+0,04", "+0,06", "+0,08"])
    ax.set(xlim=(-0.001, 0.112), ylim=(len(estimates) - 0.5, -1.08))
    plt.show()
