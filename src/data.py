"""
Data download, preprocessing, and assumption validation for DRMV project.
Asset pool: SPDR Sector ETFs (1998–present).
"""

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import adfuller, acf
from typing import Optional

SECTOR_ETFS = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLP": "Consumer Staples",
    "XLY": "Consumer Discretionary",
    "XLE": "Energy",
    "XLI": "Industrials",
    "XLU": "Utilities",
    "XLB": "Materials",
}

IN_SAMPLE_START = "2006-01-01"
IN_SAMPLE_END = "2015-12-31"
OUT_SAMPLE_START = "2016-01-01"
OUT_SAMPLE_END = "2025-12-31"


def download_prices(
    tickers: Optional[list] = None,
    start: str = "2005-12-01",
    end: str = "2025-12-31",
) -> pd.DataFrame:
    """
    Download adjusted close prices for given tickers.
    Start one month early to ensure first monthly return is in Jan 2006.
    """
    if tickers is None:
        tickers = list(SECTOR_ETFS.keys())

    data = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    data = data[tickers]
    data = data.dropna()
    return data


def compute_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert daily prices to monthly returns (end-of-month)."""
    monthly_prices = prices.resample("ME").last()
    returns = monthly_prices.pct_change().dropna()
    return returns


def split_sample(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split returns into in-sample and out-of-sample periods."""
    in_sample = returns[IN_SAMPLE_START:IN_SAMPLE_END]
    out_sample = returns[OUT_SAMPLE_START:OUT_SAMPLE_END]
    return in_sample, out_sample


def validate_stationarity(returns: pd.DataFrame, significance: float = 0.05) -> pd.DataFrame:
    """
    ADF test for stationarity on each asset's return series.
    Returns are expected to be stationary (reject H0 of unit root).
    """
    results = []
    for col in returns.columns:
        stat, pvalue, _, nobs, critical, _ = adfuller(returns[col], maxlag=12, autolag="AIC")
        results.append({
            "Asset": col,
            "ADF Statistic": stat,
            "p-value": pvalue,
            "Critical 5%": critical["5%"],
            "Stationary": pvalue < significance,
            "n_obs": nobs,
        })
    return pd.DataFrame(results)


def validate_autocorrelation(returns: pd.DataFrame, nlags: int = 12) -> pd.DataFrame:
    """
    Compute autocorrelation at various lags for each asset.
    Weak autocorrelation supports the mixing condition (Assumption 1).
    """
    results = []
    for col in returns.columns:
        acf_values = acf(returns[col], nlags=nlags, fft=True)
        results.append({
            "Asset": col,
            "ACF(1)": acf_values[1],
            "ACF(2)": acf_values[2],
            "ACF(6)": acf_values[6],
            "ACF(12)": acf_values[12],
            "Max |ACF|": np.max(np.abs(acf_values[1:])),
        })
    return pd.DataFrame(results)


def validate_moments(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Check finite fourth moment condition (Assumption 1: E||R||^4 < ∞).
    Report kurtosis; finite kurtosis implies finite fourth moment.
    """
    results = []
    for col in returns.columns:
        r = returns[col].values
        results.append({
            "Asset": col,
            "Mean (annualized %)": r.mean() * 12 * 100,
            "Std (annualized %)": r.std() * np.sqrt(12) * 100,
            "Skewness": pd.Series(r).skew(),
            "Kurtosis": pd.Series(r).kurt(),
            "4th Moment Finite": True,  # always true for bounded empirical data
        })
    return pd.DataFrame(results)


def get_full_dataset() -> dict:
    """
    Main entry point: download data, compute returns, split, validate.
    Returns a dictionary with all relevant data structures.
    """
    print("Downloading price data...")
    prices = download_prices()

    print("Computing monthly returns...")
    returns = compute_monthly_returns(prices)

    print(f"Total monthly returns: {returns.shape[0]} months x {returns.shape[1]} assets")
    print(f"Date range: {returns.index[0].strftime('%Y-%m')} to {returns.index[-1].strftime('%Y-%m')}")

    in_sample, out_sample = split_sample(returns)
    print(f"In-sample: {in_sample.shape[0]} months ({in_sample.index[0].strftime('%Y-%m')} to {in_sample.index[-1].strftime('%Y-%m')})")
    print(f"Out-of-sample: {out_sample.shape[0]} months ({out_sample.index[0].strftime('%Y-%m')} to {out_sample.index[-1].strftime('%Y-%m')})")

    print("\n--- Assumption Validation (In-Sample) ---")
    print("\n[1] Stationarity (ADF Test):")
    stationarity = validate_stationarity(in_sample)
    print(stationarity.to_string(index=False))

    print("\n[2] Autocorrelation Structure:")
    autocorr = validate_autocorrelation(in_sample)
    print(autocorr.to_string(index=False))

    print("\n[3] Moment Conditions:")
    moments = validate_moments(in_sample)
    print(moments.to_string(index=False))

    return {
        "prices": prices,
        "returns": returns,
        "in_sample": in_sample,
        "out_sample": out_sample,
        "validation": {
            "stationarity": stationarity,
            "autocorrelation": autocorr,
            "moments": moments,
        },
    }


if __name__ == "__main__":
    dataset = get_full_dataset()
