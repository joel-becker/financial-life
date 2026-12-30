import numpy as np
import pytest

from config import parameters
from models.income_paths import ConstantRealIncomePath, LinearGrowthIncomePath
from models.personal_finance import PersonalFinanceModel
from tests.test_tax_flow import make_params

AGI_BOOM = {
    "cdf_points": {2: 0.5, 5: 0.7, 10: 0.9, 20: 1.0},
    "wage_multiplier": 0.0,
    "returns_multiplier": 10.0,
}


def make_lifetime_params(**overrides):
    params = make_params(
        m=200,
        years=61,
        years_until_retirement=35,
        years_until_death=61,
        claim_age=65,
        retirement_income=5000,
        min_income=15000,
        income_path=LinearGrowthIncomePath(50000, 0.03, 5000),
        inflation_rate=0.02,
        ar_inflation_coefficients=[0.7],
        ar_inflation_sd=0.005,
        income_fraction_consumed_before_retirement=0.0,
        income_fraction_consumed_after_retirement=0.0,
        wealth_fraction_consumed_before_retirement=1.15,
        wealth_fraction_consumed_after_retirement=1.05,
        minimum_consumption=20000,
        portfolio_weights=np.array([0.7, 0.15, 0.15]),
        asset_returns=parameters.DEFAULT_ASSET_RETURNS,
        asset_volatilities=parameters.DEFAULT_ASSET_VOLATILITIES,
        asset_correlations=parameters.DEFAULT_ASSET_CORRELATIONS,
    )
    params.update(overrides)
    return params


def simulate(params, seed=0):
    np.random.seed(seed)
    model = PersonalFinanceModel(params)
    model.simulate()
    return model


def opening_balance(balance, start):
    # results hold year-end balances, so a year opens on last year's close
    return np.column_stack([np.full(balance.shape[0], start), balance[:, :-1]])


def unexplained_money(model):
    # closing wealth minus (opening wealth + income + returns - tax
    # - spending - donations), for every path and year
    results = model.get_results()
    real_returns = (1 + model.market_returns) / (1 + model.inflation) - 1
    market = opening_balance(results["market"], model.market_start)
    account = opening_balance(
        results["retirement_account"], model.retirement_account_start
    )
    cash = opening_balance(results["cash"], model.cash_start)
    expected_closing_wealth = (
        (cash + market + account)
        + (market + account) * real_returns
        + cash * ((1 + model.r) / (1 + model.inflation) - 1)
        + results["real_pre_tax_income"]
        - results["tax_paid"]
        - results["consumption"]
        - results["charitable_donations"]
    )
    return results["financial_wealth"] - expected_closing_wealth


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="default"),
        pytest.param({"tax_region": "UK"}, id="uk"),
        pytest.param({"tax_region": "New York"}, id="new_york"),
        pytest.param(
            {"cash_start": 0, "market_start": 0, "retirement_account_start": 0},
            id="starts_with_nothing",
        ),
        pytest.param(
            {
                "years_until_retirement": -5,
                "years": 21,
                "years_until_death": 21,
                "current_age": 70,
                "retirement_account_start": 1000000,
            },
            id="already_retired",
        ),
        pytest.param(
            {
                "wealth_fraction_consumed_before_retirement": 2.0,
                "wealth_fraction_consumed_after_retirement": 2.0,
                "income_fraction_consumed_before_retirement": 2.0,
                "income_fraction_consumed_after_retirement": 2.0,
            },
            id="overspender",
        ),
        pytest.param(
            {"minimum_consumption": 50000, "income_path": ConstantRealIncomePath(20000, 5000)},
            id="minimum_consumption_above_income",
        ),
        pytest.param(
            {"charitable_giving_rate": 1.0, "charitable_giving_cap": 100000,
             "retirement_contribution_rate": 0.5},
            id="gives_everything_away",
        ),
        pytest.param({"agi_params": AGI_BOOM}, id="agi_boom_with_huge_volatility"),
        pytest.param({"r": 0.1, "inflation_rate": 0.05}, id="high_interest_rate"),
        pytest.param(
            {"min_cash_threshold": 50000, "max_cash_threshold": 10000},
            id="cash_thresholds_crossed",
        ),
    ],
)
def test_money_is_conserved_every_year_on_every_path(overrides):
    # Spending beyond the money available used to be forgiven: the shortfall
    # went to cash, and negative cash was then reset to zero
    model = simulate(make_lifetime_params(**overrides))
    results = model.get_results()

    tolerance = 1e-6 + 1e-9 * np.abs(results["financial_wealth"]).max()
    assert np.abs(unexplained_money(model)).max() < tolerance

    for balance in ("cash", "market", "retirement_account", "consumption",
                    "retirement_withdrawals", "charitable_donations"):
        assert results[balance].min() >= 0, balance


def make_single_year_model(cash, retirement_account, is_retired, current_age=70, **overrides):
    params = make_params(
        years=1,
        years_until_retirement=0 if is_retired else 5,
        years_until_death=20,
        current_age=current_age,
        cash_start=cash,
        market_start=0,
        retirement_account_start=retirement_account,
        min_cash_threshold=0,
        retirement_income=0,
        minimum_consumption=40000,
        claim_age=99,
        tax_region="Texas",
        r=0.0,
    )
    params.update(overrides)
    model = PersonalFinanceModel(params)
    model.income = np.zeros((1, 1))
    model.initialize_simulation()
    model.simulate_year(0, np.zeros((1, 1)))
    return model


def test_retiree_shortfall_is_a_taxed_withdrawal():
    # 40k of spending with 10k of cash: the other 30k, and the tax on
    # taking it out, come from the retirement account
    model = make_single_year_model(10000, 500000, is_retired=True)
    assert model.consumption[0, 0] == pytest.approx(40000, abs=1)
    withdrawal = model.retirement_withdrawals[0, 0]
    assert withdrawal == pytest.approx(30000 + model.tax_paid[0, 0], abs=1)
    assert model.tax_paid[0, 0] > 0
    assert model.retirement_account[0, 0] == pytest.approx(500000 - withdrawal)
    assert model.cash[0, 0] == pytest.approx(0, abs=1)


def test_spending_stops_when_all_the_money_is_gone():
    model = make_single_year_model(5000, 10000, is_retired=True)
    assert model.consumption[0, 0] == pytest.approx(15000, abs=1)
    assert model.financial_wealth[0, 0] == pytest.approx(0, abs=1)


def test_worker_cannot_spend_the_retirement_account_before_it_is_penalty_free():
    young = make_single_year_model(5000, 500000, is_retired=False, current_age=45)
    assert young.consumption[0, 0] == pytest.approx(5000)
    assert young.retirement_account[0, 0] == 500000
    old = make_single_year_model(5000, 500000, is_retired=False, current_age=60)
    assert old.consumption[0, 0] == pytest.approx(40000, abs=1)
    assert old.retirement_account[0, 0] < 500000


def test_asset_cannot_lose_more_than_its_value():
    np.random.seed(0)
    model = PersonalFinanceModel(make_lifetime_params(agi_params=AGI_BOOM))
    assert model.generate_market_returns().min() == -1


def test_donations_do_not_eat_into_minimum_consumption():
    # 5% contributions, tax and giving 100% of income leaves less than nothing
    model = simulate(
        make_lifetime_params(charitable_giving_rate=1.0, charitable_giving_cap=100000)
    )
    gave = model.charitable_donations > 0
    assert gave.any()
    assert model.consumption[gave].min() >= 20000 - 1e-6
