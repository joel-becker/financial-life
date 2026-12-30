from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import squigglepy as sq

from models.analysis import (
    PlanRunsOutOfMoneyError,
    certainty_equivalent,
    describe_change,
    marginal_change_analysis,
    run_simulation,
    small_changes,
    tilt_towards_asset,
)
from models.income_paths import ARIncomePath
from tests.test_tax_flow import make_params


def make_plan(**overrides):
    # The app's defaults for the inputs the advice changes
    return make_params(**{
        "m": 50,
        "years": 61,
        "years_until_retirement": 40,
        "years_until_death": 61,
        "claim_age": 70,
        "income_fraction_consumed_before_retirement": 0.0,
        "income_fraction_consumed_after_retirement": 0.0,
        "wealth_fraction_consumed_before_retirement": 1.15,
        "wealth_fraction_consumed_after_retirement": 1.05,
        "portfolio_weights": np.array([0.7, 0.15, 0.15]),
        "asset_returns": np.array([0.07, 0.03, 0.05]),
        "asset_volatilities": np.array([0.15, 0.05, 0.10]),
        "asset_correlations": np.eye(3),
        **overrides,
    })


def new_values(plan, parameter):
    return [changed[parameter] for name, changed in small_changes(plan) if name == parameter]


# Certainty equivalents


@pytest.mark.parametrize("risk_aversion", [0, 1, 3])
def test_steady_spending_is_worth_exactly_itself(risk_aversion):
    spending = np.full((3, 4), 30000.0)
    assert certainty_equivalent(spending, risk_aversion) == pytest.approx(30000)


def test_certainty_equivalent_matches_hand_calculation():
    spending = np.array([[1.0, 4.0]])
    assert certainty_equivalent(spending, 0) == pytest.approx(2.5)
    assert certainty_equivalent(spending, 1) == pytest.approx(2.0)
    # CRRA 3: (mean of 1 and 1/16) ** (-1/2)
    assert certainty_equivalent(spending, 3) == pytest.approx((17 / 32) ** -0.5)


def test_a_year_with_no_spending_is_worthless_unless_risk_neutral():
    spending = np.array([[0.0, 40000.0]])
    assert certainty_equivalent(spending, 0) == pytest.approx(20000)
    assert certainty_equivalent(spending, 1) == 0
    assert certainty_equivalent(spending, 3) == 0


# Which changes are tested


def test_consumption_changes_go_both_ways_above_one():
    # The old cap of 1.0 turned both "increase" and "decrease" into 1.0
    plan = make_plan()
    before = new_values(plan, "wealth_fraction_consumed_before_retirement")
    after = new_values(plan, "wealth_fraction_consumed_after_retirement")
    assert before == pytest.approx([1.05, 1.25])
    assert after == pytest.approx([0.95, 1.15])


def test_changes_stay_within_the_sliders():
    plan = make_plan(
        wealth_fraction_consumed_before_retirement=2.0, retirement_contribution_rate=0.0
    )
    assert new_values(plan, "wealth_fraction_consumed_before_retirement") == [1.9, 2.0]
    assert new_values(plan, "retirement_contribution_rate") == [0.0, 0.05]


def test_retirement_age_change_moves_work_and_benefits_together():
    changes = [changed for name, changed in small_changes(make_plan()) if name == "claim_age"]
    assert changes == [
        {"claim_age": 68, "years_until_retirement": 38},
        {"claim_age": 72, "years_until_retirement": 42},
    ]


def test_retirement_cannot_move_before_today():
    plan = make_plan(claim_age=31, years_until_retirement=1)
    assert new_values(plan, "claim_age") == [30, 33]


def test_someone_already_retired_gets_no_retirement_age_advice():
    assert new_values(make_plan(claim_age=25, years_until_retirement=-5), "claim_age") == []


def test_tilting_keeps_weights_valid():
    np.testing.assert_allclose(tilt_towards_asset([0.7, 0.15, 0.15], 0), [0.8, 0.1, 0.1])
    np.testing.assert_allclose(tilt_towards_asset([1.0, 0.0, 0.0], 1), [0.95 / 1.05, 0.1 / 1.05, 0])
    np.testing.assert_allclose(tilt_towards_asset([1.0], 0), [1.0])


# Results


def test_changes_that_make_no_difference_are_left_out():
    # Fully in stocks already, and already at the top of the consumption slider
    plan = make_plan(
        portfolio_weights=np.array([1.0, 0.0, 0.0]),
        wealth_fraction_consumed_before_retirement=2.0,
    )
    results = marginal_change_analysis(plan, 1)
    assert results
    for result in results:
        assert not np.array_equal(result["old_value"], result["new_value"])


def test_high_risk_aversion_still_separates_the_plans():
    # Comparing raw CRRA(3) utilities gave 0.00% for every change
    impacts = [abs(r["percent_improvement"]) for r in marginal_change_analysis(make_plan(), 3)]
    assert impacts[0] > 0.1
    assert impacts == sorted(impacts, reverse=True)


def test_plan_that_runs_out_of_money_is_reported():
    plan = make_plan(
        min_income=0, minimum_consumption=0, retirement_income=0, cash_start=0, market_start=0,
        retirement_account_start=0, years_until_retirement=0, claim_age=30,
    )
    with pytest.raises(PlanRunsOutOfMoneyError):
        marginal_change_analysis(plan, 1)


@pytest.mark.parametrize("parameter, old, new, expected", [
    ("wealth_fraction_consumed_before_retirement", 1.15, 1.25,
     "Increase the fraction of annualized wealth you consume before retirement from 1.15 to 1.25."),
    ("retirement_contribution_rate", 0.05, 0.0,
     "Decrease your retirement contribution rate from 5% to 0%."),
    ("claim_age", 70, 68, "Decrease your retirement age from 70 to 68."),
    ("portfolio_weights", [0.5, 0.5], [0.6, 0.4], "Change your portfolio to stocks 60.0%, bonds 40.0%."),
])
def test_descriptions_give_the_plan_that_was_tested(parameter, old, new, expected):
    change = {"parameter": parameter, "old_value": old, "new_value": new}
    assert describe_change(change, ["stocks", "bonds"]) == expected


# Repeatable random draws


def test_simulation_repeats_exactly_with_a_sampled_income_baseline():
    # squigglepy has its own random generator, which np.random.seed doesn't reach
    plan = make_plan(income_path=ARIncomePath(sq.to(45000, 55000), [0.5, 0.3], 5000))
    first, second = run_simulation(plan), run_simulation(plan)
    np.testing.assert_array_equal(first["consumption"], second["consumption"])


def test_simulations_running_at_once_do_not_disturb_each_other():
    plan = make_plan(m=200)
    expected = run_simulation(plan)["consumption"]
    with ThreadPoolExecutor(8) as pool:
        for results in pool.map(run_simulation, [plan] * 24):
            np.testing.assert_array_equal(results["consumption"], expected)
