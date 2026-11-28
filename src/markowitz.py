"""
Classical Mean-Variance (Markowitz) portfolio optimization and 1/N benchmark.
"""

import numpy as np
import cvxpy as cp
from typing import Optional


def solve_markowitz(
    mu: np.ndarray,
    Sigma: np.ndarray,
    target_return: float,
    allow_short: bool = True,
    max_leverage: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Solve the classical Markowitz mean-variance optimization:
        min  φ^T Σ φ
        s.t. φ^T 1 = 1
             φ^T μ >= ρ
             (optional) ||φ||_1 <= max_leverage

    Parameters
    ----------
    mu : (d,) expected return vector
    Sigma : (d, d) covariance matrix
    target_return : annualized target return ρ (monthly = ρ/12)
    allow_short : if False, add φ >= 0 constraint
    max_leverage : if set, constrain sum(|φ_i|) <= max_leverage

    Returns
    -------
    Optimal portfolio weights φ, or None if infeasible.
    """
    d = len(mu)
    phi = cp.Variable(d)

    objective = cp.Minimize(cp.quad_form(phi, Sigma))

    constraints = [
        cp.sum(phi) == 1,
        phi @ mu >= target_return,
    ]

    if not allow_short:
        constraints.append(phi >= 0)

    if max_leverage is not None:
        constraints.append(cp.norm1(phi) <= max_leverage)

    prob = cp.Problem(objective, constraints)

    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if prob.status in ("optimal", "optimal_inaccurate"):
            return phi.value
        return None
    except cp.SolverError:
        return None


def solve_min_variance(
    Sigma: np.ndarray,
    allow_short: bool = True,
    max_leverage: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Global minimum variance portfolio (no return target).
        min  φ^T Σ φ
        s.t. φ^T 1 = 1
    """
    d = Sigma.shape[0]
    phi = cp.Variable(d)

    objective = cp.Minimize(cp.quad_form(phi, Sigma))
    constraints = [cp.sum(phi) == 1]

    if not allow_short:
        constraints.append(phi >= 0)
    if max_leverage is not None:
        constraints.append(cp.norm1(phi) <= max_leverage)

    prob = cp.Problem(objective, constraints)

    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if prob.status in ("optimal", "optimal_inaccurate"):
            return phi.value
        return None
    except cp.SolverError:
        return None


def equal_weight_portfolio(d: int) -> np.ndarray:
    """1/N equal-weight portfolio."""
    return np.ones(d) / d


def portfolio_stats(weights: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> dict:
    """Compute portfolio expected return and volatility (monthly)."""
    ret = weights @ mu
    vol = np.sqrt(weights @ Sigma @ weights)
    sharpe_monthly = ret / vol if vol > 0 else 0.0
    return {
        "return_monthly": ret,
        "return_annual": ret * 12,
        "vol_monthly": vol,
        "vol_annual": vol * np.sqrt(12),
        "sharpe_annual": sharpe_monthly * np.sqrt(12),
        "leverage": np.sum(np.abs(weights)),
        "max_weight": np.max(weights),
        "min_weight": np.min(weights),
    }


if __name__ == "__main__":
    np.random.seed(42)
    d = 9
    mu = np.random.randn(d) * 0.01
    Sigma = np.eye(d) * 0.04 + np.ones((d, d)) * 0.01
    Sigma = (Sigma + Sigma.T) / 2

    print("=== Classical Markowitz ===")
    w = solve_markowitz(mu, Sigma, target_return=0.01)
    if w is not None:
        stats = portfolio_stats(w, mu, Sigma)
        print(f"Weights: {np.round(w, 3)}")
        print(f"Stats: {stats}")

    print("\n=== Equal Weight ===")
    w_eq = equal_weight_portfolio(d)
    stats_eq = portfolio_stats(w_eq, mu, Sigma)
    print(f"Weights: {np.round(w_eq, 3)}")
    print(f"Stats: {stats_eq}")
