import numpy as np
import pytest
import squigglepy as sq

from models.income_paths import ARIncomePath
from models.personal_finance import PersonalFinanceModel
from tests.test_tax_flow import make_params


@pytest.mark.parametrize(
    "overrides",
    [
        {"income_path": ARIncomePath(sq.to(45000, 55000), [0.5, 0.3], 5000)},
        {"retirement_income": sq.to(30000, 50000), "inflation_rate": sq.to(0.01, 0.03)},
    ],
)
def test_numpy_seed_reproduces_a_run_with_distribution_inputs(overrides):
    # Plans are compared under one np.random.seed; distribution inputs are
    # sampled by squigglepy, which ignored it, so identical plans differed
    def consumption_with_seed(seed):
        np.random.seed(seed)
        model = PersonalFinanceModel(
            make_params(m=50, years=20, years_until_retirement=10,
                        years_until_death=20, **overrides)
        )
        model.simulate()
        return model.consumption

    np.testing.assert_array_equal(consumption_with_seed(0), consumption_with_seed(0))
    assert not np.array_equal(consumption_with_seed(0), consumption_with_seed(1))
