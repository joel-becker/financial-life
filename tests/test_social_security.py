import numpy as np
import pytest

from models.income_paths import ConstantRealIncomePath
from models.personal_finance import PersonalFinanceModel
from tests.test_tax_flow import make_params


def make_retired_model(career_years, annual_income, total_years=45):
    # model at claim age with a career of the given length
    params = make_params(
        m=1,
        years=total_years,
        years_until_retirement=career_years,
        years_until_death=total_years,
        claim_age=67,
        current_age=30,
    )
    model = PersonalFinanceModel(params)
    model.income = np.zeros((1, total_years))
    model.income[0, :career_years] = annual_income
    return model


def test_short_career_earns_less_than_35_year_career():
    # AIME averages the top 35 years including zeros, so a 10-year career
    # at the same salary must produce a smaller benefit
    short = make_retired_model(career_years=10, annual_income=80000.0)
    long = make_retired_model(career_years=35, annual_income=80000.0)
    benefit_short = short.calculate_us_social_security(37, np.array([67]))
    benefit_long = long.calculate_us_social_security(37, np.array([67]))
    assert benefit_short[0] < benefit_long[0]
    assert benefit_short[0] > 0


def test_career_beyond_35_years_uses_top_35():
    # years beyond the top 35 must not change the average when all years
    # pay the same
    career_35 = make_retired_model(35, 80000.0, total_years=45)
    career_37 = make_retired_model(37, 80000.0, total_years=45)
    b35 = career_35.calculate_us_social_security(40, np.array([67]))
    b37 = career_37.calculate_us_social_security(40, np.array([67]))
    assert b35[0] == pytest.approx(b37[0], abs=0.01)


def test_before_claim_age_is_zero():
    model = make_retired_model(35, 80000.0)
    benefit = model.calculate_us_social_security(20, np.array([50]))
    assert benefit[0] == 0.0


def test_exact_pia_all_three_bands():
    # AIME 6666.67 (35y at 80k) with 2026 bend points 1286/7749
    model = make_retired_model(35, 80000.0)
    benefit = model.calculate_us_social_security(37, np.array([67]))
    aime = 80000.0 * 35 / (35 * 12)
    expected_monthly = 0.9 * 1286.0 + 0.32 * (aime - 1286.0)
    assert benefit[0] == pytest.approx(expected_monthly * 12, abs=1.0)


def test_early_claiming_reduces_benefit():
    # claiming at 62 must pay ~30% less than at FRA (67), never more
    def benefit_at(claim_age):
        params = make_params(
            m=1,
            years=45,
            years_until_retirement=32,
            years_until_death=45,
            claim_age=claim_age,
            current_age=30,
        )
        model = PersonalFinanceModel(params)
        model.income = np.zeros((1, 45))
        model.income[0, :32] = 60000.0
        return model.calculate_us_social_security(37, np.array([claim_age]))[0]

    at_62, at_67 = benefit_at(62), benefit_at(67)
    assert at_62 < at_67
    assert at_62 / at_67 == pytest.approx(0.70, abs=0.01)


def benefit_at_claim_age(claim_age, annual_income=150000.0):
    params = make_params(
        m=1,
        years=60,
        years_until_retirement=32,
        years_until_death=60,
        claim_age=claim_age,
        current_age=30,
    )
    model = PersonalFinanceModel(params)
    model.income = np.zeros((1, 60))
    model.income[0, :32] = annual_income
    return model.calculate_us_social_security(45, np.array([max(claim_age, 62)]))[0]


def test_claim_age_clamped_to_ssa_range():
    # SSA pays no earlier than 62 and credits stop at 70
    assert benefit_at_claim_age(40) == pytest.approx(benefit_at_claim_age(62))
    assert benefit_at_claim_age(75) == pytest.approx(benefit_at_claim_age(70))
    assert benefit_at_claim_age(40) > 0


def test_benefits_monotone_in_claim_age():
    # later claiming can never pay less per year, including for high
    # earners whose benefit hits the age-dependent cap
    for income in (80000.0, 250000.0):
        benefits = [benefit_at_claim_age(a, income) for a in range(62, 71)]
        assert all(b2 >= b1 - 0.01 for b1, b2 in zip(benefits, benefits[1:])), benefits


# UK State Pension claiming and accrual

def make_uk_model(current_age, years_until_retirement, years=40):
    params = make_params(
        m=1, years=years, years_until_retirement=max(years_until_retirement, 0),
        years_until_death=years, tax_region="UK",
        claim_age=current_age + years_until_retirement, current_age=current_age,
    )
    return PersonalFinanceModel(params)


@pytest.mark.parametrize("current_age, state_pension_age", [(66, 66), (60, 67), (30, 68)])
def test_uk_pension_not_paid_before_state_pension_age(current_age, state_pension_age):
    # retiring at 45 must not start the State Pension early; its age rises
    # to 67 and then 68 for people born later
    model = make_uk_model(current_age, years_until_retirement=45 - current_age)
    assert np.all(model.calculate_uk_pension(0, state_pension_age - 1) == 0)
    assert np.all(model.calculate_uk_pension(0, state_pension_age) > 0)


def test_uk_pension_accrues_from_working_years():
    # retiring at 45 with an assumed working life from age 22 gives 23 of
    # 35 qualifying years, not the full pension
    model = make_uk_model(current_age=30, years_until_retirement=15)
    benefit = model.calculate_uk_pension(38, np.array([68]))[0]
    assert benefit == pytest.approx(23.0 / 35.0 * model.tax_system.uk_full_pension)


def test_uk_pension_never_negative():
    # already-retired user older than their nominal claim age previously
    # produced a NEGATIVE pension
    model = make_uk_model(current_age=70, years_until_retirement=-5, years=20)
    benefit = model.calculate_uk_pension(0, np.array([70]))[0]
    assert benefit >= 0.0
    assert benefit == pytest.approx(model.tax_system.uk_full_pension)


# Working life before the simulation starts

def simulate_pension(current_age, retirement_age, **overrides):
    params = make_params(
        m=1,
        years=91 - current_age,
        years_until_death=91 - current_age,
        current_age=current_age,
        years_until_retirement=retirement_age - current_age,
        claim_age=max(retirement_age, 67),
        income_path=ConstantRealIncomePath(80000, 0),
    )
    params.update(overrides)
    model = PersonalFinanceModel(params)
    model.simulate()
    return model.pension_income[0, -1]


def test_benefit_does_not_depend_on_age_at_the_start_of_the_simulation():
    # Only simulated years used to count: starting at 50 credited 17 of 35
    # years, and someone already retired got nothing
    expected = simulate_pension(22, 67)
    assert expected > 25000
    assert simulate_pension(50, 67) == pytest.approx(expected)
    assert simulate_pension(75, 67) == pytest.approx(expected)


def test_past_earnings_stop_at_the_actual_retirement_age():
    # retired at 42, 18 years ago: 20 years of earnings, not 38
    assert simulate_pension(60, 42) == pytest.approx(simulate_pension(30, 42))
    assert 0 < simulate_pension(60, 42) < simulate_pension(60, 67)
    uk = {"tax_region": "UK"}
    assert simulate_pension(60, 42, **uk) == pytest.approx(simulate_pension(30, 42, **uk))


@pytest.mark.parametrize("tax_region", ["California", "UK"])
def test_no_pension_under_ten_years_of_work(tax_region):
    assert simulate_pension(22, 31, tax_region=tax_region) == 0
    assert simulate_pension(22, 32, tax_region=tax_region) > 0


def test_agi_wage_multiplier_does_not_rewrite_past_earnings():
    agi = {"cdf_points": {1: 1.0}, "wage_multiplier": 0.0, "returns_multiplier": 1.0}
    assert simulate_pension(66, 67, agi_params=agi) == pytest.approx(
        simulate_pension(66, 66)
    )
