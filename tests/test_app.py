from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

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
