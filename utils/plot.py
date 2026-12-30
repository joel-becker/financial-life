import matplotlib
import numpy as np
from matplotlib import ticker
from matplotlib.figure import Figure

import create_style_script as css

# Match figures to the Streamlit theme (backgrounds, text, tick colors)
matplotlib.rcParams.update(css.mplstyle)

CREDIBILITY_INTERVALS = [0.5, 0.8, 0.95]
CURRENCY_NAMES = {"$": "dollars", "£": "pounds"}


def summarise_paths(paths):
    """Reduce simulated paths (one row each, one column per year) to what a chart shows."""
    lower_tails = [(1 - interval) / 2 for interval in CREDIBILITY_INTERVALS]
    upper_tails = [1 - tail for tail in lower_tails]
    lower_and_upper = np.quantile(paths, [lower_tails, upper_tails], axis=0)
    return {
        "mean": paths.mean(axis=0),
        "lower": lower_and_upper[0],
        "upper": lower_and_upper[1],
        "lowest": paths.min(),
    }


def plot_model_output(summaries, variables, currency):
    shown = {name: summary for name, summary in summaries.items() if name in variables}
    # Not pyplot, whose shared state isn't safe across Streamlit's session threads
    fig = Figure(figsize=(6, 3 * len(shown)))
    axs = fig.subplots(nrows=len(shown), squeeze=False)
    for ax, (name, summary) in zip(axs[:, 0], shown.items(), strict=True):
        plot_variable(ax, name, summary, currency)
    fig.tight_layout()
    return fig


def plot_variable(ax, name, summary, currency):
    ax.plot(summary["mean"], color=css.primary_color, linewidth=2)

    years = range(len(summary["mean"]))
    n_intervals = len(CREDIBILITY_INTERVALS)
    for i in reversed(range(n_intervals)):  # widest first
        ax.fill_between(
            years,
            summary["lower"][i],
            summary["upper"][i],
            color=css.primary_color,
            alpha=0.3 * (i + 1) / n_intervals,
            label=f"{CREDIBILITY_INTERVALS[i]:.0%} credibility interval",
        )
    ax.legend()

    ax.set_title(name.replace("_", " ").title())
    ax.set_xlabel("Years from present")
    if name == "inflation":
        ax.set_ylabel("Yearly rate")
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(1.0))
    else:
        ax.set_ylabel(f"Today's {CURRENCY_NAMES[currency]}")
        ax.yaxis.set_major_formatter(
            lambda amount, _: f"{'-' if amount < 0 else ''}{currency}{abs(amount):,.0f}"
        )
    if summary["lowest"] >= 0:
        ax.set_ylim(bottom=0)

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=css.primary_color, linestyle="dashed", linewidth=0.5, alpha=0.1)
