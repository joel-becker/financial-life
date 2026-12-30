import pandas as pd
import pytest

from get_data import yearly_real_returns


def test_each_years_return_is_paired_with_the_same_years_inflation():
    days = pd.bdate_range("2019-01-01", "2023-06-30", tz="America/New_York")
    prices = pd.Series(100.0, index=days)
    prices[days.year >= 2022] = 120.0
    months = pd.date_range("2018-01-01", "2023-06-01", freq="MS")
    consumer_price_index = pd.Series(100.0, index=months)
    consumer_price_index[months >= "2021-12-01"] = 150.0

    real_returns = yearly_real_returns(prices, consumer_price_index)

    # 2019 has no earlier December price, and 2023 isn't over yet
    assert real_returns.to_dict() == pytest.approx({2020: 0, 2021: 1 / 1.5 - 1, 2022: 0.2})
