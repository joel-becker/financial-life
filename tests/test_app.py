from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import utils.plot
from models.personal_finance import PersonalFinanceModel

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    return run_cleanly(at)


def run_cleanly(at):
    at.run()
    assert [e.message for e in at.exception] == []
    return at


def widget(widgets, label):
    (match,) = [w for w in widgets if w.label == label]
    return match


def set_values(at, widgets, values):
    for label, value in values.items():
        widget(widgets, label).set_value(value)
    return run_cleanly(at)


@pytest.fixture
def simulated_params(monkeypatch):
    """The params of every simulation the app runs, newest last."""
    seen = []
    original_init = PersonalFinanceModel.__init__

    def recording_init(self, params):
        seen.append(params)
        original_init(self, params)

    monkeypatch.setattr(PersonalFinanceModel, "__init__", recording_init)
    return seen


def advice_table(at):
    at.button[0].click()
    run_cleanly(at)
    return at.dataframe[0].value


# Every mode the page offers


def test_app_runs_at_its_defaults(app):
    assert not app.error
    assert not app.warning


def test_app_runs_in_every_tax_region(app):
    for region in widget(app.selectbox, "Select tax region").options:
        set_values(app, app.selectbox, {"Select tax region": region})


@pytest.mark.parametrize("region, currency", [("Texas", "$"), ("UK", "£")])
def test_charts_use_the_currency_of_the_tax_region(monkeypatch, app, region, currency):
    currencies = []
    draw = utils.plot.plot_model_output

    def recording_draw(summaries, variables, currency):
        currencies.append(currency)
        return draw(summaries, variables, currency)

    monkeypatch.setattr(utils.plot, "plot_model_output", recording_draw)
    set_values(app, app.selectbox, {"Select tax region": region})
    assert currencies == [currency]


def test_app_runs_with_every_income_path(app):
    for path in widget(app.selectbox, "Select income path type").options:
        set_values(app, app.selectbox, {"Select income path type": path})


def test_app_runs_with_agi_scenario(app):
    widget(app.checkbox, "Enable AGI scenario modeling").check()
    run_cleanly(app)


def test_app_plots_every_variable(app):
    variables = app.multiselect[0]
    variables.set_value(variables.options)
    run_cleanly(app)


@pytest.mark.parametrize("n_assets", [1, 2, 4, 10])
def test_app_runs_with_custom_portfolio(app, n_assets):
    set_values(app, app.selectbox, {"Select portfolio type": "Custom"})
    set_values(app, app.number_input, {"Number of assets": n_assets})


@pytest.mark.parametrize("current_age", [80, 90])
def test_app_runs_for_someone_already_retired(app, current_age):
    set_values(app, app.slider, {"Current age": current_age})


# Portfolio weights


def test_default_weights_reach_the_model_unchanged(simulated_params, app):
    np.testing.assert_array_equal(simulated_params[-1]["portfolio_weights"], [0.7, 0.15, 0.15])


@pytest.mark.parametrize("stock_weight, expected", [
    (0.5, [0.625, 0.1875, 0.1875]),
    (1.0, [1 / 1.3, 0.15 / 1.3, 0.15 / 1.3]),
])
def test_simple_weights_are_scaled_to_one_with_a_warning(
    simulated_params, app, stock_weight, expected
):
    set_values(app, app.slider, {"Stock allocation": stock_weight})
    np.testing.assert_allclose(simulated_params[-1]["portfolio_weights"], expected)
    assert "scaled to 100%" in app.warning[0].value


@pytest.mark.parametrize("n_assets", [2, 5])
def test_custom_weights_sum_to_one_after_changing_the_number_of_assets(
    simulated_params, app, n_assets
):
    # Existing weight sliders keep their value, so 3 to 5 assets sums to 1.4
    set_values(app, app.selectbox, {"Select portfolio type": "Custom"})
    set_values(app, app.number_input, {"Number of assets": n_assets})
    weights = simulated_params[-1]["portfolio_weights"]
    assert len(weights) == n_assets
    assert weights.sum() == pytest.approx(1)


# Inputs that can't be simulated


def test_unreadable_ar_coefficients_are_explained(app):
    set_values(app, app.selectbox, {"Select income path type": "Autoregressive"})
    for text in ["abc", "0.5,", ""]:
        set_values(app, app.text_input, {"AR coefficients (comma-separated)": text})
        assert "AR coefficients" in app.error[0].value


def test_autoregressive_income_can_start_from_zero(app):
    set_values(app, app.selectbox, {"Select income path type": "Autoregressive"})
    set_values(app, app.number_input, {"Base income": 0})
    assert not app.error


def test_falling_agi_probabilities_are_explained(app):
    widget(app.checkbox, "Enable AGI scenario modeling").check()
    run_cleanly(app)
    set_values(app, app.slider, {"2 years": 0.5})
    assert "AGI probabilities" in app.error[0].value


def test_impossible_correlations_are_explained(app):
    set_values(app, app.selectbox, {"Select portfolio type": "Custom"})
    set_values(app, app.slider, {"Corr 1-2": -1.0, "Corr 1-3": -1.0, "Corr 2-3": 1.0})
    assert not app.error
    set_values(app, app.slider, {"Corr 2-3": -1.0})
    assert "correlations" in app.error[0].value


def test_every_problem_is_listed_at_once(app):
    set_values(app, app.slider, {
        "Current age": 95,
        "Minimum cash on hand": 45_000,
        "Stock allocation": 0.0,
        "Bond allocation": 0.0,
        "Real estate allocation": 0.0,
    })
    messages = " ".join(e.value for e in app.error)
    assert len(app.error) == 3
    assert "age at death" in messages
    assert "cash on hand" in messages
    assert "weight above zero" in messages


# The advice section


@pytest.mark.parametrize("region", ["California", "UK"])
def test_advice_runs_at_every_risk_aversion(app, region):
    set_values(app, app.selectbox, {"Select tax region": region})
    for level in app.radio[0].options:
        app.radio[0].set_value(level)
        assert len(advice_table(app)) == 5


@pytest.mark.parametrize("n_assets", [1, 2, 4])
def test_advice_runs_for_any_number_of_assets(app, n_assets):
    set_values(app, app.selectbox, {"Select portfolio type": "Custom"})
    set_values(app, app.number_input, {"Number of assets": n_assets})
    assert len(advice_table(app)) > 0
