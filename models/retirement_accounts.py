import numpy as np

# IRS Uniform Lifetime Table (Publication 590-B, Table III): years over which
# to spread the balance, from age 72 to 120
FIRST_AGE_IN_TABLE = 72
UNIFORM_LIFETIME_TABLE = [
    27.4, 26.5, 25.5, 24.6, 23.7, 22.9, 22.0, 21.1, 20.2, 19.4,
    18.5, 17.7, 16.8, 16.0, 15.2, 14.4, 13.7, 12.9, 12.2, 11.5,
    10.8, 10.1, 9.5, 8.9, 8.4, 7.8, 7.3, 6.8, 6.4, 6.0,
    5.6, 5.2, 4.9, 4.6, 4.3, 4.1, 3.9, 3.7, 3.5, 3.4,
    3.3, 3.1, 3.0, 2.9, 2.8, 2.7, 2.5, 2.3, 2.0,
]


class RetirementAccounts:
    """Contribution limits and required minimum distributions (RMDs) for
    one region, treated as constant in real terms — see TaxSystem."""

    def __init__(self, region):
        self.region = region
        self._initialize_account_parameters()

    def _initialize_account_parameters(self):
        if self.region == "UK":
            self._initialize_uk_parameters()
        elif self.region in ["California", "Massachusetts", "New York", "DC", "Texas"]:
            self._initialize_us_parameters()
        else:
            raise ValueError(f"Unsupported region: {self.region}")

    def _initialize_uk_parameters(self):
        # UK 2025/26; the lifetime allowance was abolished in 2024
        self.pension_annual_allowance = 60000
        # Normal minimum pension age from April 2028 (55 until then)
        self.penalty_free_age = 57

    def _initialize_us_parameters(self):
        # US 2026 limits
        self.traditional_401k_limit = 24500
        self.roth_401k_limit = 24500
        self.traditional_ira_limit = 7500
        self.roth_ira_limit = 7500
        self.catchup_contribution_age = 50
        self.catchup_401k = 8000
        self.catchup_401k_ages_60_to_63 = 11250
        self.catchup_ira = 1100
        # First whole age past 59.5, when the 10% early-withdrawal tax ends
        self.penalty_free_age = 60

    def calculate_contribution(self, income, age, contribution_rate):
        if self.region == "UK":
            return self._calculate_uk_pension_contribution(income, contribution_rate)
        elif self.region in ["California", "Massachusetts", "New York", "DC", "Texas"]:
            return self._calculate_us_401k_contribution(income, age, contribution_rate)

    def _calculate_uk_pension_contribution(self, income, contribution_rate):
        contribution = income * contribution_rate
        return np.minimum(contribution, self.pension_annual_allowance)

    def _calculate_us_401k_contribution(self, income, age, contribution_rate):
        base_contribution = income * contribution_rate
        limit = self.traditional_401k_limit
        if 60 <= age <= 63:
            limit += self.catchup_401k_ages_60_to_63
        elif age >= self.catchup_contribution_age:
            limit += self.catchup_401k
        return np.minimum(base_contribution, limit)

    def calculate_rmd(self, account_balance, age, birth_year):
        """The least a retiree must withdraw this year, from the balance at
        the end of last year. UK pensions have no such rule."""
        # SECURE 2.0: from age 73, or 75 for anyone born in 1960 or later
        first_rmd_age = 75 if birth_year >= 1960 else 73
        if self.region == "UK" or age < first_rmd_age:
            return np.zeros_like(account_balance)
        row = min(int(age) - FIRST_AGE_IN_TABLE, len(UNIFORM_LIFETIME_TABLE) - 1)
        return account_balance / UNIFORM_LIFETIME_TABLE[row]
