"""
Performance evaluation metrics for portfolio strategies.
Focus on risk control: Sharpe, drawdown, tail risk (Sortino, VaR, CVaR).
"""

import numpy as np
import pandas as pd


def compute_metrics(returns: np.ndarray | pd.Series, rf_annual: float = 0.02) -> dict:
    """
    Compute full suite of performance metrics for a return series.

    Parameters
    ----------
    returns : monthly return series
    rf_annual : annual risk-free rate (default 2%)

    Returns
    -------
    Dictionary of performance metrics.
    """
    if isinstance(returns, pd.Series):
        returns = returns.values

    rf_monthly = rf_annual / 12
    excess = returns - rf_monthly

    n = len(returns)
    total_return = np.prod(1 + returns) - 1
    ann_return = (1 + total_return) ** (12 / n) - 1
    ann_vol = returns.std(ddof=1) * np.sqrt(12)

    # Sharpe Ratio
    sharpe = (ann_return - rf_annual) / ann_vol if ann_vol > 0 else 0.0

    # Sortino Ratio (downside deviation)
    downside = returns[returns < 0]
    downside_vol = np.sqrt(np.mean(downside**2)) * np.sqrt(12) if len(downside) > 0 else 1e-10
    sortino = (ann_return - rf_annual) / downside_vol

    # Maximum Drawdown
    cum_returns = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cum_returns)
    drawdowns = cum_returns / running_max - 1
    max_drawdown = drawdowns.min()

    # Calmar Ratio
    calmar = ann_return / abs(max_drawdown) if max_drawdown != 0 else 0.0

    # VaR and CVaR (95%)
    var_95 = np.percentile(returns, 5)
    cvar_95 = returns[returns <= var_95].mean() if np.any(returns <= var_95) else var_95

    # Worst month
    worst_month = returns.min()

    # Win rate
    win_rate = np.mean(returns > 0)

    return {
        "Annualized Return (%)": ann_return * 100,
        "Annualized Volatility (%)": ann_vol * 100,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Max Drawdown (%)": max_drawdown * 100,
        "Calmar Ratio": calmar,
        "95% VaR (monthly %)": var_95 * 100,
        "95% CVaR (monthly %)": cvar_95 * 100,
        "Worst Month (%)": worst_month * 100,
        "Win Rate (%)": win_rate * 100,
        "Total Return (%)": total_return * 100,
        "N Months": n,
    }


def compute_rolling_drawdown(returns: np.ndarray | pd.Series) -> np.ndarray:
    """Compute drawdown time series from monthly returns."""
    if isinstance(returns, pd.Series):
        returns = returns.values
    cum_returns = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cum_returns)
    return cum_returns / running_max - 1


def metrics_table(results: dict[str, np.ndarray], rf_annual: float = 0.02) -> pd.DataFrame:
    """
    Create a comparison table of metrics for multiple strategies.

    Parameters
    ----------
    results : dict mapping strategy name -> monthly return array
    rf_annual : annual risk-free rate

    Returns
    -------
    DataFrame with strategies as columns, metrics as rows.
    """
    all_metrics = {}
    for name, rets in results.items():
        all_metrics[name] = compute_metrics(rets, rf_annual)

    df = pd.DataFrame(all_metrics)
    return df
