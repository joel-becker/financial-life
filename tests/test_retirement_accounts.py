import numpy as np
import pytest

from models.retirement_accounts import RetirementAccounts


# RMDs

@pytest.mark.parametrize("birth_year, first_age", [(1953, 73), (1959, 73), (1960, 75), (1996, 75)])
def test_rmd_start_age_depends_on_birth_year(birth_year, first_age):
    accounts = RetirementAccounts("California")
    balance = np.array([100000.0])
    assert accounts.calculate_rmd(balance, first_age - 1, birth_year)[0] == 0
    assert accounts.calculate_rmd(balance, first_age, birth_year)[0] > 0


@pytest.mark.parametrize("age, denominator", [(75, 24.6), (90, 12.2), (110, 3.5), (120, 2.0), (125, 2.0)])
def test_rmd_follows_the_irs_uniform_lifetime_table(age, denominator):
    accounts = RetirementAccounts("California")
    rmd = accounts.calculate_rmd(np.array([100000.0]), age, 1996)
    assert rmd[0] == pytest.approx(100000.0 / denominator)


def test_uk_has_no_rmd():
    uk = RetirementAccounts("UK")
    assert uk.calculate_rmd(np.array([100000.0]), 80, 1946)[0] == 0


# Contribution limits

def test_us_401k_limit_applies():
    accounts = RetirementAccounts("California")
    contribution = accounts.calculate_contribution(
        np.array([500000.0]), np.array([40]), 0.1
    )
    assert contribution[0] == 24500.0


@pytest.mark.parametrize(
    "age, limit", [(49, 24500), (50, 32500), (59, 32500), (60, 35750), (63, 35750), (64, 32500)]
)
def test_us_catchup_from_50_is_larger_at_60_to_63(age, limit):
    accounts = RetirementAccounts("California")
    contribution = accounts.calculate_contribution(np.array([500000.0]), age, 0.1)
    assert contribution[0] == limit
