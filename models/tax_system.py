import numpy as np

# The year the first simulated year stands for: the vintage of the US figures
SIMULATION_START_YEAR = 2026


class TaxSystem:
    """Tax math for one region.

    Monetary thresholds are treated as constant in REAL terms: the
    simulation runs on inflation-adjusted dollars, and since US federal
    brackets (and, roughly, the other thresholds) are indexed to
    inflation, holding them fixed in real terms is the intended
    approximation. Each block below is commented with its tax-year
    vintage; when refreshing, replace a block wholesale.
    """

    def __init__(self, region):
        self.region = region
        self._initialize_tax_parameters()

    def _initialize_tax_parameters(self):
        if self.region == "UK":
            self._initialize_uk_parameters()
        elif self.region in ["California", "Massachusetts", "New York", "DC", "Texas"]:
            self._initialize_us_parameters()
            if self.region == "California":
                self._initialize_california_parameters()
            elif self.region == "Massachusetts":
                self._initialize_massachusetts_parameters()
            elif self.region == "New York":
                self._initialize_new_york_parameters()
            elif self.region == "DC":
                self._initialize_dc_parameters()
            elif self.region == "Texas":
                self._initialize_texas_parameters()
        else:
            raise ValueError(f"Unsupported tax region: {self.region}")

    def _initialize_uk_parameters(self):
        # UK 2025/26 tax year
        self.personal_allowance = 12570.0
        self.personal_allowance_income_limit = 100000.0
        self.basic_rate_threshold = 50270.0
        self.higher_rate_threshold = 125140.0  # additional rate starts here
        self.basic_rate = 0.20
        self.higher_rate = 0.40
        self.additional_rate = 0.45
        self.ni_primary_threshold = 12570.0
        self.ni_upper_earnings_limit = 50270.0
        self.ni_basic_rate = 0.08
        self.ni_higher_rate = 0.02
        self.capital_gains_allowance = 3000.0
        self.capital_gains_basic_rate = 0.18
        self.capital_gains_higher_rate = 0.24
        self.uk_full_pension = 11973.0  # full new State Pension 2025/26
        self.uk_qualifying_years = 35.0

    def uk_state_pension_age(self, birth_year):
        # Already in law: rises to 67 by 2028 and to 68 by 2046. Birth years
        # part-way through a rise are rounded to the nearer age
        if birth_year <= 1960:
            return 66
        return 67 if birth_year <= 1977 else 68

    def _initialize_us_parameters(self):
        # Federal parameters, 2026 tax year (single filer)
        self.federal_brackets = [
            (0.0, 0.10), (12400.0, 0.12), (50400.0, 0.22),
            (105700.0, 0.24), (201775.0, 0.32), (256225.0, 0.35),
            (640600.0, 0.37)
        ]
        self.standard_deduction = 16100.0
        self.ss_wage_base = 184500.0
        self.ss_rate = 0.062
        self.medicare_rate = 0.0145
        self.capital_gains_brackets = [
            (0.0, 0.0), (49450.0, 0.15), (545500.0, 0.20)
        ]
        # Net capital losses offset at most this much ordinary income per
        # year; carryforwards are not modeled
        self.capital_loss_limit = 3000.0
        # Net Investment Income Tax and Additional Medicare Tax (single
        # filer; thresholds are statutory and NOT inflation-indexed)
        self.niit_rate = 0.038
        self.niit_threshold = 200000.0
        self.additional_medicare_rate = 0.009
        self.additional_medicare_threshold = 200000.0
        self.bend_points = [1286.0, 7749.0]
        self.pia_factors = [0.9, 0.32, 0.15]
        self.fra = 67.0
        # Maximum monthly SS benefit by claiming age, 2026
        self.ss_max_monthly_benefit = {62: 2969.0, 67: 4152.0, 70: 5181.0}
        self.charitable_donation_limit = 0.60

    # State blocks: 2026 tax year, single filer

    def _initialize_california_parameters(self):
        # The last step is the 1% Behavioral Health Services Tax, whose
        # threshold is not indexed
        self.state_brackets = [
            (0.0, 0.01), (11456.0, 0.02), (27157.0, 0.04),
            (42861.0, 0.06), (59498.0, 0.08), (75197.0, 0.093),
            (384109.0, 0.103), (460927.0, 0.113), (768213.0, 0.123),
            (1000000.0, 0.133)
        ]
        self.state_standard_deduction = 5900.0

    def _initialize_massachusetts_parameters(self):
        # Flat 5%, plus the 4% surtax on high incomes
        self.state_brackets = [(0.0, 0.05), (1107750.0, 0.09)]
        self.ma_personal_exemption = 4400.0

    def _initialize_new_york_parameters(self):
        # State tax only; New York City's own income tax is not modeled
        self.state_brackets = [
            (0.0, 0.039), (8500.0, 0.044), (11700.0, 0.0515),
            (13900.0, 0.054), (80650.0, 0.059), (215400.0, 0.0685),
            (1077550.0, 0.0965), (5000000.0, 0.103), (25000000.0, 0.109)
        ]
        self.state_standard_deduction = 8000.0

    def _initialize_dc_parameters(self):
        self.state_brackets = [
            (0.0, 0.04), (10000.0, 0.06), (40000.0, 0.065),
            (60000.0, 0.085), (250000.0, 0.0925), (500000.0, 0.0975),
            (1000000.0, 0.1075)
        ]
        self.state_standard_deduction = 15000.0

    def _initialize_texas_parameters(self):
        # Texas has no state income tax
        self.state_brackets = [(0.0, 0.0)]
        self.state_standard_deduction = 0.0

    def calculate_tax(self, income, capital_gains=0, charitable_donations=0,
                      wage_income=None, state_exempt_income=0):
        # state_exempt_income is the part of income that only the federal
        # government taxes (Social Security: every state here exempts it).
        # wage_income is the payroll-tax base (FICA / National Insurance
        # apply to wages only, not pensions or retirement withdrawals);
        # defaults to income for backward-looking callers taxing pure wages
        if wage_income is None:
            wage_income = income
        if self.region == "UK":
            return self._calculate_uk_tax(income, capital_gains, wage_income)
        elif self.region in ["California", "Massachusetts", "New York", "DC", "Texas"]:
            return self._calculate_us_tax(income, capital_gains, charitable_donations, wage_income, state_exempt_income)

    def _calculate_us_tax(self, income, capital_gains, charitable_donations, wage_income, state_exempt_income):
        # Net capital losses offset at most capital_loss_limit of ordinary
        # income; gains above zero are taxed at LTCG rates
        capped_gains = np.maximum(capital_gains, -self.capital_loss_limit)
        loss_offset = np.minimum(capped_gains, 0.0)
        positive_gains = np.maximum(capped_gains, 0.0)

        agi = income + capped_gains

        # Limit charitable donations to 60% of AGI
        deductible_donations = np.minimum(
            charitable_donations, np.maximum(agi, 0) * self.charitable_donation_limit
        )

        # Filers take the LARGER of the standard deduction and itemized
        # deductions (donations are the only itemized deduction modeled).
        # Deduction not used up by ordinary income shelters capital gains,
        # which are then taxed at LTCG brackets STACKED on top of ordinary
        # taxable income. States tax gains as ordinary income.
        federal_deduction = np.maximum(self.standard_deduction, deductible_donations)
        ordinary_income = np.maximum(income + loss_offset, 0)
        federal_taxable = np.maximum(ordinary_income - federal_deduction, 0)
        unused_deduction = np.maximum(federal_deduction - ordinary_income, 0)
        taxable_gains = np.maximum(positive_gains - unused_deduction, 0)

        federal_income_tax = self._calculate_bracketed_tax(federal_taxable, self.federal_brackets)
        capital_gains_tax = self._calculate_bracketed_tax(
            federal_taxable + taxable_gains, self.capital_gains_brackets
        ) - self._calculate_bracketed_tax(federal_taxable, self.capital_gains_brackets)
        state_income_tax = self._calculate_state_tax(
            ordinary_income - state_exempt_income + positive_gains, deductible_donations
        )
        ss_tax = np.minimum(wage_income, self.ss_wage_base) * self.ss_rate
        medicare_tax = wage_income * self.medicare_rate
        # NIIT: 3.8% on investment income above the MAGI threshold
        niit = self.niit_rate * np.minimum(
            positive_gains, np.maximum(agi - self.niit_threshold, 0)
        )
        # Additional Medicare: 0.9% on wages above the threshold
        additional_medicare = self.additional_medicare_rate * np.maximum(
            wage_income - self.additional_medicare_threshold, 0
        )

        return (federal_income_tax + state_income_tax + ss_tax + medicare_tax
                + capital_gains_tax + niit + additional_medicare)

    def _calculate_uk_tax(self, income, capital_gains, wage_income):
        # The allowance shrinks by 1 for every 2 of income above the limit
        allowance_lost = np.maximum(income - self.personal_allowance_income_limit, 0.0) / 2
        personal_allowance = np.maximum(self.personal_allowance - allowance_lost, 0.0)
        taxable_income = np.maximum(income - personal_allowance, 0.0)
        basic_rate_tax = np.minimum(taxable_income, self.basic_rate_threshold - self.personal_allowance) * self.basic_rate
        higher_rate_tax = np.maximum(np.minimum(taxable_income, self.higher_rate_threshold) - (self.basic_rate_threshold - self.personal_allowance), 0.0) * self.higher_rate
        additional_rate_tax = np.maximum(taxable_income - self.higher_rate_threshold, 0.0) * self.additional_rate

        total_income_tax = basic_rate_tax + higher_rate_tax + additional_rate_tax
        
        ni_contributions = np.minimum(np.maximum(wage_income - self.ni_primary_threshold, 0.0), self.ni_upper_earnings_limit - self.ni_primary_threshold) * self.ni_basic_rate + np.maximum(wage_income - self.ni_upper_earnings_limit, 0.0) * self.ni_higher_rate

        # Gains stack on TAXABLE income against the basic-rate band (the
        # personal allowance does not shelter gains)
        basic_band_remaining = np.maximum(
            (self.basic_rate_threshold - self.personal_allowance) - taxable_income, 0.0
        )
        taxable_capital_gains = np.maximum(capital_gains - self.capital_gains_allowance, 0.0)
        capital_gains_tax = np.minimum(taxable_capital_gains, basic_band_remaining) * self.capital_gains_basic_rate + np.maximum(taxable_capital_gains - basic_band_remaining, 0.0) * self.capital_gains_higher_rate

        return total_income_tax + ni_contributions + capital_gains_tax

    def _calculate_state_tax(self, income_before_deductions, deductible_donations):
        if self.region == "Massachusetts":
            # A personal exemption on top of donations, not instead of them
            deduction = self.ma_personal_exemption + deductible_donations
        else:
            deduction = np.maximum(self.state_standard_deduction, deductible_donations)
        taxable_income = np.maximum(income_before_deductions - deduction, 0)
        return self._calculate_bracketed_tax(taxable_income, self.state_brackets)

    def _calculate_bracketed_tax(self, amount, brackets):
        tax = np.zeros_like(amount, dtype=np.float64)
        for i, (threshold, rate) in enumerate(brackets):
            if i == len(brackets) - 1:
                tax += np.maximum(amount - threshold, 0.0) * rate
            else:
                next_threshold = brackets[i+1][0]
                tax += np.minimum(np.maximum(amount - threshold, 0.0), next_threshold - threshold) * rate
        return tax

