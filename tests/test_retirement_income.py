import numpy as np
import pytest

from models.personal_finance import PersonalFinanceModel
from tests.test_tax_flow import make_params


def make_retiree_model(**overrides):
    # retired from t=5 of a 10-year sim, min_income floor present
    params = make_params(
        m=1,
        years=10,
        years_until_retirement=5,
        years_until_death=10,
        retirement_income=40000,
        min_income=30000,
        claim_age=99,  # no SS within horizon; isolates retirement_income
    )
    params.update(overrides)
    model = PersonalFinanceModel(params)
    model.inflation = np.zeros((1, 10))
    return model


def test_min_income_floor_applies_to_working_years_only():
    # the floor is a reservation wage; it must not resurrect labor income
    # for retirees
    model = make_retiree_model()
    model.income = np.zeros((1, 10))
    model.income[0, :5] = 20000.0  # below the 30k floor
    model.apply_income_floor()
    assert np.all(model.income[0, :5] == 30000.0)
    assert np.all(model.income[0, 5:] == 0.0)


def test_retirement_income_received_after_retirement():
    model = make_retiree_model()
    model.income = np.zeros((1, 10))
    total = model.calculate_total_income(6, 36)
    assert total[0] == pytest.approx(40000.0)


def test_retirement_income_not_received_while_working():
    model = make_retiree_model()
    model.income = np.zeros((1, 10))
    model.income[0, :5] = 100000.0
    total = model.calculate_total_income(2, 32)
    assert total[0] == pytest.approx(100000.0)


def test_retirement_income_pays_no_payroll_tax():
    # retirement income is ordinary income but not wages
    model = make_retiree_model()
    model.income = np.zeros((1, 10))
    model.initialize_simulation()
    model.simulate_year(6, np.zeros((1, 10)))
    expected_tax = model.tax_system.calculate_tax(
        model.real_taxable_income[:, 6],
        np.array([0.0]),
        np.array([0.0]),
        wage_income=np.array([0.0]),
    )
    assert model.tax_paid[0, 6] == pytest.approx(expected_tax[0])


def test_years_until_retirement_clamped_to_zero():
    # retirement age below current age must mean "already retired", not a
    # negative array slice that floors phantom wages into most years
    model = make_retiree_model(years_until_retirement=-10, min_income=15000)
    np.random.seed(0)
    model.simulate()
    assert np.all(model.income == 0.0)
    assert np.all(model.retirement_contributions == 0.0)


def test_future_pension_counted_in_total_wealth_during_simulation():
    # pension_income must be populated for ALL years before the simulation
    # loop; previously calculate_total_wealth always saw zeros ahead of t
    # and omitted the entire pension annuity from total_wealth
    params = make_params(
        m=1, years=40, years_until_retirement=30, years_until_death=40,
        claim_age=67, current_age=30,
    )
    seen = []
    model = PersonalFinanceModel(params)
    original = model.calculate_future_pension

    def probe(t):
        value = original(t)
        seen.append((t, float(value[0])))
        return value

    model.calculate_future_pension = probe
    np.random.seed(1)
    model.simulate()
    early_calls = [v for t, v in seen if t == 0]
    assert early_calls and early_calls[0] > 0


def test_pension_paid_while_still_working_counts_as_wealth():
    # Benefits start at 70 even for someone who works until 75; the years in
    # between used to be left out of future pension wealth
    params = make_params(
        m=1, years=30, years_until_retirement=15, years_until_death=30,
        claim_age=75, current_age=60,
    )
    model = PersonalFinanceModel(params)
    model.simulate()
    benefit = model.pension_income[0, -1]
    assert model.pension_income[0, 9] == 0
    assert model.pension_income[0, 10] == benefit > 0
    assert model.calculate_future_pension(0)[0] == pytest.approx(20 * benefit)


def test_future_retirement_income_counts_as_wealth():
    # It was received but never planned for: a retiree living on it alone
    # was told to consume next to nothing
    model = make_retiree_model(cash_start=0, market_start=0, retirement_account_start=0,
                               tax_region="Texas")
    model.initialize_simulation()
    assert model.calculate_future_retirement_income(0)[0] == 5 * 40000
    assert model.calculate_future_retirement_income(8)[0] == 2 * 40000
    model.calculate_total_wealth(8)
    assert 60000 < model.total_wealth[0, 8] < 80000


# Required minimum distributions

def simulate_rich_retiree(**overrides):
    # pension and income cover all spending, so nothing is withdrawn by choice
    params = make_params(
        years=20, years_until_death=20, years_until_retirement=0, claim_age=67,
        current_age=70, retirement_income=60000, retirement_account_start=1000000,
        income_fraction_consumed_after_retirement=0.5,
        wealth_fraction_consumed_after_retirement=0.0,
    )
    params.update(overrides)
    np.random.seed(0)
    model = PersonalFinanceModel(params)
    model.simulate()
    return model


def test_retirees_take_and_pay_tax_on_required_distributions():
    # these were never applied: the account could grow untaxed until death
    model = simulate_rich_retiree()
    withdrawals = model.retirement_withdrawals[0]
    # born in 1956: from age 73, year 3, based on the balance a year earlier
    assert np.all(withdrawals[:3] == 0)
    assert withdrawals[3] == pytest.approx(model.retirement_account[0, 2] / 26.5)
    assert np.all(withdrawals[3:] > 0)
    taxable = model.real_taxable_income[0]
    assert taxable[3] - taxable[2] == pytest.approx(withdrawals[3], abs=500)
    # the unspent part is saved, not lost
    assert model.savings[0, 3] > model.savings[0, 2]


def test_no_required_distribution_while_still_working():
    model = simulate_rich_retiree(years_until_retirement=8)
    assert np.all(model.retirement_withdrawals[0, :8] == 0)
    assert model.retirement_withdrawals[0, 8] > 0
