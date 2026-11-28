"""
Rolling horizon backtest engine.
Implements the two-phase protocol:
  - In-sample (2006–2015): expanding window, first trade at month 25
  - Out-of-sample (2016–2025): fixed 10-year rolling window, all hyperparams frozen
"""

import numpy as np
import pandas as pd
from typing import Optional

from .markowitz import solve_markowitz, solve_min_variance, equal_weight_portfolio
from .drmv import drmv_pipeline, solve_drmv_fixed_delta, compute_delta_rwpi, newey_west_variance


MIN_TRAIN_MONTHS = 24  # minimum training window before first trade
TARGET_RETURN_ANNUAL = 0.10
CONFIDENCE_DELTA = 0.95
CONFIDENCE_ALPHA = 0.95


def run_backtest(
    returns: pd.DataFrame,
    strategy: str = "drmv",
    min_train: int = MIN_TRAIN_MONTHS,
    target_return_annual: float = TARGET_RETURN_ANNUAL,
    allow_short: bool = True,
    max_leverage: Optional[float] = None,
    fixed_delta: Optional[float] = None,
) -> dict:
    """
    Run rolling-horizon backtest for a given strategy.

    Parameters
    ----------
    returns : DataFrame of monthly returns (full period, e.g. 2006–2025)
    strategy : one of "markowitz", "drmv", "equal_weight", "drmv_fixed_delta"
    min_train : minimum months of training data before first trade
    target_return_annual : annual target return ρ
    allow_short : allow short selling
    max_leverage : leverage constraint
    fixed_delta : if strategy="drmv_fixed_delta", use this constant δ

    Returns
    -------
    Dictionary with:
      - portfolio_returns: Series of realized monthly returns
      - weights_history: DataFrame of weights over time
      - delta_history: Series of δ values (for DRMV strategies)
      - metadata: dict of strategy parameters
    """
    target_monthly = target_return_annual / 12
    n_total = len(returns)
    d = returns.shape[1]
    asset_names = returns.columns.tolist()

    portfolio_returns = []
    weights_history = []
    delta_history = []
    dates = []

    for t in range(min_train, n_total):
        # Training window: all data from start up to (not including) month t
        train_data = returns.iloc[:t].values
        n_train = train_data.shape[0]

        # Current month's actual return (for realized P&L)
        actual_return = returns.iloc[t].values

        # Compute weights depending on strategy
        weights = None
        delta_t = np.nan

        if strategy == "equal_weight":
            weights = equal_weight_portfolio(d)

        elif strategy == "markowitz":
            mu_n = train_data.mean(axis=0)
            Sigma_n = np.cov(train_data.T, ddof=1)
            min_eig = np.linalg.eigvalsh(Sigma_n).min()
            if min_eig < 1e-8:
                Sigma_n += 1e-6 * np.eye(d)

            weights = solve_markowitz(
                mu_n, Sigma_n, target_monthly,
                allow_short=allow_short, max_leverage=max_leverage
            )
            if weights is None:
                weights = solve_min_variance(
                    Sigma_n, allow_short=allow_short, max_leverage=max_leverage
                )

        elif strategy == "drmv":
            result = drmv_pipeline(
                train_data, target_monthly,
                confidence_delta=CONFIDENCE_DELTA,
                confidence_alpha=CONFIDENCE_ALPHA,
                allow_short=allow_short,
                max_leverage=max_leverage,
            )
            if result["status"] == "success" and result["phi_drmv"] is not None:
                weights = result["phi_drmv"]
                delta_t = result["delta"]
            elif result.get("phi_markowitz") is not None:
                weights = result["phi_markowitz"]

        elif strategy == "drmv_fixed_delta":
            mu_n = train_data.mean(axis=0)
            Sigma_n = np.cov(train_data.T, ddof=1)
            min_eig = np.linalg.eigvalsh(Sigma_n).min()
            if min_eig < 1e-8:
                Sigma_n += 1e-6 * np.eye(d)

            delta_t = fixed_delta if fixed_delta else 0.0001
            weights = solve_drmv_fixed_delta(
                mu_n, Sigma_n, delta_t, target_monthly,
                allow_short=allow_short, max_leverage=max_leverage
            )
            if weights is None:
                weights = solve_min_variance(
                    Sigma_n, allow_short=allow_short, max_leverage=max_leverage
                )

        # Fallback to equal weight if everything fails
        if weights is None:
            weights = equal_weight_portfolio(d)

        # Record
        port_ret = weights @ actual_return
        portfolio_returns.append(port_ret)
        weights_history.append(weights)
        delta_history.append(delta_t)
        dates.append(returns.index[t])

    portfolio_returns = pd.Series(portfolio_returns, index=dates, name=strategy)
    weights_df = pd.DataFrame(weights_history, index=dates, columns=asset_names)
    delta_series = pd.Series(delta_history, index=dates, name="delta")

    return {
        "portfolio_returns": portfolio_returns,
        "weights_history": weights_df,
        "delta_history": delta_series,
        "metadata": {
            "strategy": strategy,
            "target_return_annual": target_return_annual,
            "min_train": min_train,
            "allow_short": allow_short,
            "max_leverage": max_leverage,
            "n_trades": len(portfolio_returns),
        },
    }


def run_all_strategies(
    returns: pd.DataFrame,
    spy_returns: Optional[pd.Series] = None,
    min_train: int = MIN_TRAIN_MONTHS,
    target_return_annual: float = TARGET_RETURN_ANNUAL,
    allow_short: bool = True,
    max_leverage: Optional[float] = None,
) -> dict:
    """
    Run all strategies and collect results for comparison.

    Returns dict of strategy_name -> backtest result dict.
    """
    strategies = {}

    print("Running Equal Weight...")
    strategies["1/N Equal Weight"] = run_backtest(
        returns, "equal_weight", min_train, target_return_annual,
        allow_short, max_leverage
    )

    print("Running Markowitz...")
    strategies["Markowitz"] = run_backtest(
        returns, "markowitz", min_train, target_return_annual,
        allow_short, max_leverage
    )

    print("Running DRMV (rolling δ)...")
    strategies["DRMV"] = run_backtest(
        returns, "drmv", min_train, target_return_annual,
        allow_short, max_leverage
    )

    # Fixed δ: use global δ estimated from first min_train months
    print("Running DRMV (fixed δ)...")
    init_data = returns.iloc[:min_train].values
    mu_init = init_data.mean(axis=0)
    Sigma_init = np.cov(init_data.T, ddof=1)
    from .markowitz import solve_markowitz as _mk
    phi_init = _mk(mu_init, Sigma_init, target_return_annual / 12)
    if phi_init is None:
        phi_init = equal_weight_portfolio(returns.shape[1])
    global_delta = compute_delta_rwpi(init_data, phi_init, CONFIDENCE_DELTA)

    strategies["DRMV (fixed δ)"] = run_backtest(
        returns, "drmv_fixed_delta", min_train, target_return_annual,
        allow_short, max_leverage, fixed_delta=global_delta
    )

    # SPY benchmark (if provided)
    if spy_returns is not None:
        aligned_spy = spy_returns.reindex(
            strategies["1/N Equal Weight"]["portfolio_returns"].index
        ).dropna()
        strategies["SPY"] = {
            "portfolio_returns": aligned_spy,
            "weights_history": None,
            "delta_history": None,
            "metadata": {"strategy": "SPY (Buy & Hold)"},
        }

    return strategies


def split_results_by_period(
    strategies: dict,
    in_sample_end: str = "2015-12-31",
) -> tuple[dict, dict]:
    """Split backtest results into in-sample and out-of-sample periods."""
    in_sample = {}
    out_sample = {}

    for name, result in strategies.items():
        rets = result["portfolio_returns"]
        in_sample[name] = rets[rets.index <= in_sample_end].values
        out_sample[name] = rets[rets.index > in_sample_end].values

    return in_sample, out_sample
