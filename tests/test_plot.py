import numpy as np
import pytest
import toml
from matplotlib.colors import to_hex

from utils.plot import plot_model_output, summarise_paths


def draw(name, paths, currency="$"):
    fig = plot_model_output({name: summarise_paths(paths)}, [name], currency)
    fig.draw_without_rendering()
    (ax,) = fig.axes
    return ax


def tick_labels(ax):
    return [tick.get_text() for tick in ax.get_yticklabels()]


def test_figures_use_streamlit_theme_background():
    # The app's figures must match the Streamlit theme background. This
    # styling used to be a side effect of importing the deleted
    # utilities.py module and silently reverted to white when that
    # import was removed.
    theme = toml.load(".streamlit/config.toml")["theme"]
    ax = draw("income", np.full((5, 4), 1000.0))
    for background in (ax.figure.get_facecolor(), ax.get_facecolor()):
        assert to_hex(background) == theme["backgroundColor"].strip().lower()


def test_summary_covers_the_middle_of_the_paths():
    summary = summarise_paths(np.arange(101.0).reshape(-1, 1))  # one year, 0 to 100
    assert summary["mean"] == pytest.approx([50])
    assert summary["lower"].ravel() == pytest.approx([25, 10, 2.5])
    assert summary["upper"].ravel() == pytest.approx([75, 90, 97.5])
    assert summary["lowest"] == 0


@pytest.mark.parametrize("currency, name", [("$", "dollars"), ("£", "pounds")])
def test_money_charts_use_the_currency_given(currency, name):
    ax = draw("savings", np.array([[-20000.0, 50000.0]]), currency)
    assert ax.get_ylabel() == f"Today's {name}"
    assert f"-{currency}20,000" in tick_labels(ax)
    assert f"{currency}40,000" in tick_labels(ax)


def test_inflation_chart_shows_percentages():
    # Every tick used to read "$0"
    ax = draw("inflation", np.array([[0.01, 0.02, 0.03]]))
    labels = tick_labels(ax)
    assert len(set(labels)) == len(labels)
    assert all(label.endswith("%") for label in labels)
