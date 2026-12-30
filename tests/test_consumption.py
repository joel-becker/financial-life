import numpy as np
import pytest

from models.personal_finance import PersonalFinanceModel
from tests.test_tax_flow import make_params


def test_minimum_consumption_is_constant_in_real_terms():
    # The model runs in real terms, so the consumption floor must not be
    # deflated again — it applies at full value in every year
    model = PersonalFinanceModel(make_params(minimum_consumption=25000))
    model.inflation = np.full((1, 3), 0.03)
    model.total_wealth[:, 2] = 0
    model.cash[:, 2] = 100000
    model.market[:, 2] = 0
    model.retirement_account[:, 2] = 0
    consumption = model.calculate_desired_consumption(
        2, np.array([1000.0]), is_retired=np.array([False]), years_left=30
    )
    assert consumption[0] == pytest.approx(25000.0)


def test_maximum_consumption_caps_spending_from_wealth_and_income():
    # 300k over 30 years is 10k a year; a limit of 1.5 allows 15k, although
    # 70% of this year's 100k income alone would be 70k. Used to do nothing
    def desired(**overrides):
        model = PersonalFinanceModel(
            make_params(maximum_consumption_fraction=1.5, **overrides)
        )
        model.total_wealth[:, 0] = 300000
        return model.calculate_desired_consumption(
            0, np.array([100000.0]), is_retired=False, years_left=30
        )[0]

    assert desired(minimum_consumption=1000) == pytest.approx(15000)
    assert desired(minimum_consumption=25000) == pytest.approx(25000)


def test_cash_earns_the_risk_free_rate_and_loses_value_to_inflation():
    model = PersonalFinanceModel(make_params(r=0.05, cash_start=10000))
    model.inflation = np.full((1, 3), 0.02)
    model.initialize_simulation()
    model.apply_returns(0, np.zeros((1, 3)))
    assert model.cash[0, 0] == pytest.approx(10000 * 1.05 / 1.02)

    # tax is due on all 500 of interest (worth 490 in today's money)
    taxed_income = 60000 + 500 / 1.02
    model.calculate_after_tax_income(0, np.array([60000.0]))
    assert model.real_taxable_income[0, 0] == pytest.approx(taxed_income)
