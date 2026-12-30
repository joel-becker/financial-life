import logging
import os

import fredapi
import matplotlib.pyplot as plt
import yfinance as yf

logger = logging.getLogger(__name__)


def december_to_december_change(series):
    """Yearly change, indexed by year. Years without a December value are left out."""
    decembers = series[series.index.month == 12]
    return decembers.groupby(decembers.index.year).last().pct_change().dropna()


def yearly_real_returns(prices, consumer_price_index):
    nominal_returns = december_to_december_change(prices)
    inflation = december_to_december_change(consumer_price_index)
    years = nominal_returns.index.intersection(inflation.index)
    return (1 + nominal_returns[years]) / (1 + inflation[years]) - 1


def main():
    logging.basicConfig(level=logging.INFO)

    # S&P 500 fund as a proxy for the market. Prices include reinvested dividends.
    prices = yf.Ticker("SPY").history(period="max")["Close"]
    # Set FRED_API_KEY in your environment
    consumer_price_index = fredapi.Fred(api_key=os.environ["FRED_API_KEY"]).get_series("CPIAUCNS")

    real_returns = yearly_real_returns(prices, consumer_price_index)
    logger.info(
        "Real returns %d to %d: mean %.1f%%, standard deviation %.1f%%",
        real_returns.index.min(),
        real_returns.index.max(),
        real_returns.mean() * 100,
        real_returns.std() * 100,
    )

    # Use this distribution to inform the asset returns in config/parameters.py
    real_returns.hist(bins=20)
    plt.show()


if __name__ == "__main__":
    main()
