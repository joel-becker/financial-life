import numpy as np

from models.income_paths import ConstantRealIncomePath, LinearGrowthIncomePath
from models.personal_finance import PersonalFinanceModel
from tests.test_tax_flow import make_params


def simulate_income(income_path):
    model = PersonalFinanceModel(
        make_params(years=40, years_until_retirement=40, years_until_death=40,
                    income_path=income_path, inflation_rate=0.02)
    )
    model.simulate()
    return model.income[0]


def test_constant_real_income_keeps_its_purchasing_power():
    # used to be deflated like nominal income: 50000 fell to 22645 by year 40
    income = simulate_income(ConstantRealIncomePath(50000, 0))
    np.testing.assert_allclose(income, 50000)


def test_nominal_income_is_deflated_from_the_second_year():
    # today's salary is already in today's money; the first year used to be
    # deflated too, turning 50000 into 49020
    income = simulate_income(LinearGrowthIncomePath(50000, 0.03, 0))
    np.testing.assert_allclose(income[:3], [50000, 51500 / 1.02, 53000 / 1.02**2])
