import numpy as np
import pytest

from models.tax_system import TaxSystem


# Bracketed federal tax — hand-computed values so silent changes to the
# bracket math or constants fail loudly

def test_federal_tax_at_50k():
    tax = TaxSystem("Texas")
    # 2026 single brackets: 12400*0.10 + (50000-12400)*0.12
    expected = 1240.0 + 37600.0 * 0.12
    result = tax._calculate_bracketed_tax(np.array([50000.0]), tax.federal_brackets)
    assert result[0] == pytest.approx(expected, abs=0.01)


def test_federal_tax_top_bracket_marginal_rate():
    tax = TaxSystem("Texas")
    at_700k = tax._calculate_bracketed_tax(np.array([700000.0]), tax.federal_brackets)
    at_threshold = tax._calculate_bracketed_tax(
        np.array([640600.0]), tax.federal_brackets
    )
    assert at_700k[0] - at_threshold[0] == pytest.approx(
        (700000 - 640600) * 0.37, abs=0.01
    )


def test_zero_income_zero_tax():
    tax = TaxSystem("California")
    assert tax.calculate_tax(np.array([0.0]))[0] == 0.0


# US total tax

def test_texas_50k_no_state_tax():
    tax = TaxSystem("Texas")
    # ordinary taxable = 50000 - 16100 standard deduction = 33900
    federal = 1240.0 + (33900.0 - 12400.0) * 0.12
    ss = 50000.0 * 0.062
    medicare = 50000.0 * 0.0145
    result = tax.calculate_tax(np.array([50000.0]))
    assert result[0] == pytest.approx(federal + ss + medicare, abs=0.01)


def test_ss_tax_capped_at_wage_base():
    tax = TaxSystem("Texas")
    ss_at_cap = 184500.0 * 0.062
    for income in [184500.0, 250000.0]:
        total = tax.calculate_tax(np.array([income]))
        federal = tax._calculate_bracketed_tax(
            np.array([income - 16100.0]), tax.federal_brackets
        )
        medicare = income * 0.0145
        additional_medicare = max(income - 200000.0, 0) * 0.009
        assert total[0] - federal[0] - medicare - additional_medicare == pytest.approx(
            ss_at_cap, abs=0.01
        )


def test_charitable_deduction_capped_at_60pct_agi():
    tax = TaxSystem("Texas")
    income = np.array([100000.0])
    above_cap = tax.calculate_tax(income, 0, np.array([90000.0]))
    at_cap = tax.calculate_tax(income, 0, np.array([60000.0]))
    assert above_cap[0] == pytest.approx(at_cap[0], abs=0.01)


# UK tax

def test_uk_50k():
    tax = TaxSystem("UK")
    income_tax = (50000.0 - 12570.0) * 0.20
    ni = (50000.0 - 12570.0) * 0.08
    result = tax.calculate_tax(np.array([50000.0]))
    assert result[0] == pytest.approx(income_tax + ni, abs=0.01)


def test_uk_below_personal_allowance():
    tax = TaxSystem("UK")
    # below both the personal allowance and the NI primary threshold
    result = tax.calculate_tax(np.array([10000.0]))
    assert result[0] == pytest.approx(0.0, abs=0.01)


# Capital gains: excluded from ordinary brackets, LTCG stacked on top

def test_gains_not_taxed_at_federal_ordinary_rates():
    tax = TaxSystem("Texas")
    base = tax.calculate_tax(np.array([100000.0]), np.array([0.0]))
    with_gains = tax.calculate_tax(np.array([100000.0]), np.array([10000.0]))
    # At 100k ordinary income, gains land entirely in the 15% LTCG band;
    # Texas has no state tax, so the marginal cost must be exactly 15%
    assert with_gains[0] - base[0] == pytest.approx(10000.0 * 0.15, abs=0.01)


def test_ltcg_brackets_stack_on_ordinary_income():
    tax = TaxSystem("Texas")
    # With zero ordinary income, gains below the 49450 threshold pay 0%
    low = tax.calculate_tax(np.array([0.0]), np.array([30000.0]))
    assert low[0] == pytest.approx(0.0, abs=0.01)
    # With 100k ordinary income the same gains start above the threshold
    base = tax.calculate_tax(np.array([100000.0]), np.array([0.0]))
    stacked = tax.calculate_tax(np.array([100000.0]), np.array([30000.0]))
    assert stacked[0] - base[0] == pytest.approx(30000.0 * 0.15, abs=0.01)


# Payroll tax applies to wages only

def test_no_payroll_tax_on_non_wage_income():
    tax = TaxSystem("Texas")
    all_wages = tax.calculate_tax(np.array([70000.0]))
    no_wages = tax.calculate_tax(np.array([70000.0]), wage_income=np.array([0.0]))
    fica = 70000.0 * (0.062 + 0.0145)
    assert all_wages[0] - no_wages[0] == pytest.approx(fica, abs=0.01)


def test_uk_no_ni_on_non_wage_income():
    tax = TaxSystem("UK")
    all_wages = tax.calculate_tax(np.array([50000.0]))
    no_wages = tax.calculate_tax(np.array([50000.0]), wage_income=np.array([0.0]))
    ni = (50000.0 - 12570.0) * 0.08
    assert all_wages[0] - no_wages[0] == pytest.approx(ni, abs=0.01)


# Standard deduction and capital-loss cap

def test_standard_deduction_zeroes_low_income_federal_tax():
    tax = TaxSystem("Texas")
    # income at the deduction: only payroll taxes remain
    result = tax.calculate_tax(np.array([16100.0]))
    payroll = 16100.0 * (0.062 + 0.0145)
    assert result[0] == pytest.approx(payroll, abs=0.01)


def test_capital_losses_offset_at_most_3000():
    tax = TaxSystem("Texas")
    base = tax.calculate_tax(np.array([100000.0]), np.array([0.0]))
    small_loss = tax.calculate_tax(np.array([100000.0]), np.array([-3000.0]))
    huge_loss = tax.calculate_tax(np.array([100000.0]), np.array([-50000.0]))
    # -50k must be treated exactly like -3k (no carryforward modeled)
    assert huge_loss[0] == pytest.approx(small_loss[0], abs=0.01)
    # and the offset saves tax at the 22% marginal rate
    assert base[0] - small_loss[0] == pytest.approx(3000.0 * 0.22, abs=0.01)


# Itemize-or-standard, deduction sheltering of gains, NIIT, Additional Medicare

def test_small_donation_does_not_beat_standard_deduction():
    tax = TaxSystem("Texas")
    no_donation = tax.calculate_tax(np.array([100000.0]), np.array([0.0]), np.array([0.0]))
    small_donation = tax.calculate_tax(np.array([100000.0]), np.array([0.0]), np.array([5000.0]))
    assert small_donation[0] == pytest.approx(no_donation[0], abs=0.01)


def test_large_donation_itemizes_instead_of_standard():
    tax = TaxSystem("Texas")
    std = tax.calculate_tax(np.array([100000.0]), np.array([0.0]), np.array([0.0]))
    itemized = tax.calculate_tax(np.array([100000.0]), np.array([0.0]), np.array([30000.0]))
    # deduction rises from 16100 to 30000; savings at the 22% marginal rate
    assert std[0] - itemized[0] == pytest.approx((30000.0 - 16100.0) * 0.22, abs=0.01)


def test_unused_deduction_shelters_capital_gains():
    tax = TaxSystem("Texas")
    # retiree: no ordinary income, 60k gains. Taxable = 60000-16100=43900,
    # entirely inside the 0% LTCG bracket -> zero tax
    result = tax.calculate_tax(
        np.array([0.0]), np.array([60000.0]), wage_income=np.array([0.0])
    )
    assert result[0] == pytest.approx(0.0, abs=0.01)
    # 70k gains: taxable gains 53900, of which 4450 above the 0% bracket
    result = tax.calculate_tax(
        np.array([0.0]), np.array([70000.0]), wage_income=np.array([0.0])
    )
    assert result[0] == pytest.approx((53900.0 - 49450.0) * 0.15, abs=0.01)


def test_niit_on_gains_above_200k_magi():
    tax = TaxSystem("Texas")
    base = tax.calculate_tax(np.array([250000.0]), np.array([0.0]))
    with_gains = tax.calculate_tax(np.array([250000.0]), np.array([50000.0]))
    # marginal on 50k gains at 250k income: 15% LTCG + 3.8% NIIT (fully above threshold)
    assert with_gains[0] - base[0] == pytest.approx(50000.0 * (0.15 + 0.038), abs=0.01)


def test_no_niit_below_200k_magi():
    tax = TaxSystem("Texas")
    base = tax.calculate_tax(np.array([100000.0]), np.array([0.0]))
    with_gains = tax.calculate_tax(np.array([100000.0]), np.array([20000.0]))
    # 120k MAGI < 200k threshold: LTCG only, no NIIT
    assert with_gains[0] - base[0] == pytest.approx(20000.0 * 0.15, abs=0.01)


def test_additional_medicare_above_200k_wages():
    tax = TaxSystem("Texas")
    all_wages = tax.calculate_tax(np.array([300000.0]))
    partial_wages = tax.calculate_tax(np.array([300000.0]), wage_income=np.array([200000.0]))
    # extra 100k of wages above the 200k threshold: medicare 1.45% + additional 0.9%
    # (SS already capped at the wage base below 200k)
    assert all_wages[0] - partial_wages[0] == pytest.approx(
        100000.0 * (0.0145 + 0.009), abs=0.01
    )


# UK CGT band must stack gains on TAXABLE income (personal allowance does
# not shelter gains)

def test_uk_cgt_band_uses_taxable_income():
    tax = TaxSystem("UK")
    # income 0, gains 60000: taxable gains 57000; basic-rate band is 37700
    # -> 37700*18% + 19300*24% = 11418.00 (HMRC treatment)
    result = tax.calculate_tax(
        np.array([0.0]), np.array([60000.0]), wage_income=np.array([0.0])
    )
    assert result[0] == pytest.approx(37700.0 * 0.18 + 19300.0 * 0.24, abs=0.01)


# Income tax, checked against the base-tax figures printed in the published
# 2026 rate schedules (single filer)

@pytest.mark.parametrize(
    "taxable_income, published_tax",
    [(50400, 5800), (105700, 17966), (201775, 41024), (256225, 58448), (640600, 192979.25)],
)
def test_federal_brackets_match_published_schedule(taxable_income, published_tax):
    tax = TaxSystem("Texas")
    result = tax._calculate_bracketed_tax(
        np.array([float(taxable_income)]), tax.federal_brackets
    )
    assert result[0] == pytest.approx(published_tax, abs=0.01)


@pytest.mark.parametrize(
    "region, taxable_income, published_tax",
    [
        ("California", 75197, 3310.88),
        ("California", 768213, 74675.27),
        ("New York", 80650, 4191),
        ("New York", 1077550, 71198),
        ("DC", 250000, 19650),
        ("DC", 1000000, 91525),
    ],
)
def test_state_brackets_match_published_schedules(region, taxable_income, published_tax):
    tax = TaxSystem(region)
    result = tax._calculate_bracketed_tax(np.array([float(taxable_income)]), tax.state_brackets)
    assert result[0] == pytest.approx(published_tax, abs=1)


@pytest.mark.parametrize(
    "region, untaxed_income, first_rate",
    [("California", 5900, 0.01), ("New York", 8000, 0.039), ("DC", 15000, 0.04),
     ("Massachusetts", 4400, 0.05)],
)
def test_state_standard_deduction_or_exemption(region, untaxed_income, first_rate):
    tax = TaxSystem(region)
    no_donations = np.array([0.0])
    income = np.array([untaxed_income + 1000.0])
    assert tax._calculate_state_tax(income - 1000, no_donations)[0] == 0
    assert tax._calculate_state_tax(income, no_donations)[0] == pytest.approx(1000 * first_rate)


@pytest.mark.parametrize("region, top_rate", [("California", 0.133), ("Massachusetts", 0.09)])
def test_million_dollar_surtaxes(region, top_rate):
    tax = TaxSystem(region)
    at_2m, at_3m = (
        tax._calculate_state_tax(np.array([income]), np.array([0.0]))[0]
        for income in (2e6, 3e6)
    )
    assert at_3m - at_2m == pytest.approx(1e6 * top_rate)


@pytest.mark.parametrize("region", ["California", "Massachusetts", "New York", "DC"])
def test_states_do_not_tax_exempt_income(region):
    # a retiree with 60k, half of it Social Security, owes the state the same
    # as one with 30k and no Social Security
    def state_tax(income, exempt):
        kwargs = {"wage_income": np.array([0.0]), "state_exempt_income": np.array([exempt])}
        federal = TaxSystem("Texas").calculate_tax(np.array([income]), **kwargs)
        return TaxSystem(region).calculate_tax(np.array([income]), **kwargs)[0] - federal[0]

    assert state_tax(60000.0, 30000.0) == pytest.approx(state_tax(30000.0, 0.0))
    assert state_tax(60000.0, 30000.0) < state_tax(60000.0, 0.0)


def test_uk_personal_allowance_tapers_away_above_100k():
    tax = TaxSystem("UK")

    def income_tax(income):
        return tax.calculate_tax(np.array([income]), wage_income=np.array([0.0]))[0]

    # between 100k and 125,140 each extra pound also exposes 50p of allowance
    assert income_tax(110000.0) - income_tax(100000.0) == pytest.approx(10000 * 0.60)
    # HMRC bands on the full 200k, with no allowance left
    assert income_tax(200000.0) == pytest.approx(
        37700 * 0.20 + (125140 - 37700) * 0.40 + (200000 - 125140) * 0.45
    )
