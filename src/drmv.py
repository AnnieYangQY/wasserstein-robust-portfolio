"""
Distributionally Robust Mean-Variance (DRMV) portfolio optimization.
Based on Blanchet, Chen & Zhou (2022), Management Science.

Core components:
1. Theorem 1: SOCP formulation of the DRMV problem (p=2)
2. Theorem 2: RWPI-based δ calibration with Newey-West long-run variance
3. Proposition 1: α_bar calibration
"""

import numpy as np
import cvxpy as cp
from scipy import stats
from typing import Optional


# ============================================================
# Newey-West Long-Run Variance Estimation
# ============================================================

def newey_west_variance(x: np.ndarray, lags: Optional[int] = None) -> float:
    """
    Newey-West (1987) HAC estimator for the long-run variance of a scalar time series.

    The long-run variance Υ = Σ_{h=-∞}^{∞} γ(h) where γ(h) is the autocovariance at lag h.
    This is estimated using a Bartlett kernel with finite lag truncation.

    Parameters
    ----------
    x : (n,) time series (demeaned internally)
    lags : number of lags; default floor(n^{1/3})

    Returns
    -------
    Long-run variance estimate (scalar, guaranteed non-negative).
    """
    n = len(x)
    if lags is None:
        lags = int(np.floor(n ** (1 / 3)))

    x_centered = x - x.mean()

    # Lag-0 autocovariance
    gamma_0 = np.dot(x_centered, x_centered) / n

    # Bartlett kernel weighted sum of autocovariances
    weighted_sum = 0.0
    for h in range(1, lags + 1):
        gamma_h = np.dot(x_centered[h:], x_centered[:-h]) / n
        weight = 1.0 - h / (lags + 1)  # Bartlett kernel
        weighted_sum += 2 * weight * gamma_h

    lr_var = gamma_0 + weighted_sum
    return max(lr_var, 0.0)  # ensure non-negative


def newey_west_matrix(X: np.ndarray, lags: Optional[int] = None) -> np.ndarray:
    """
    Multivariate Newey-West estimator for the long-run covariance matrix.

    Parameters
    ----------
    X : (n, d) matrix of time series (each column is a variable)
    lags : number of lags; default floor(n^{1/3})

    Returns
    -------
    (d, d) long-run covariance matrix (PSD).
    """
    n, d = X.shape
    if lags is None:
        lags = int(np.floor(n ** (1 / 3)))

    X_centered = X - X.mean(axis=0)

    # Lag-0
    Gamma_0 = X_centered.T @ X_centered / n

    # Weighted sum
    S = Gamma_0.copy()
    for h in range(1, lags + 1):
        Gamma_h = X_centered[h:].T @ X_centered[:-h] / n
        weight = 1.0 - h / (lags + 1)
        S += weight * (Gamma_h + Gamma_h.T)

    # Force PSD via eigenvalue clipping
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals = np.maximum(eigvals, 0.0)
    S = eigvecs @ np.diag(eigvals) @ eigvecs.T

    return S


# ============================================================
# RWPI: δ Calibration (Theorem 2)
# ============================================================

def compute_delta_rwpi(
    returns: np.ndarray,
    phi_markowitz: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """
    Calibrate δ using Robust Wasserstein Profile Inference (RWPI).

    Based on BCZ Theorem 2: under Assumption 1, the profile statistic
    converges at rate √n with long-run variance Υ_g. We choose δ such that
    the true optimal portfolio lies in the DRMV feasible set with
    probability ≥ (1 - δ₀).

    For p=2, the calibration reduces to:
        δ = z²_{1-δ₀} · Υ_g / n

    where Υ_g is the long-run variance of the portfolio return process
    g(R_t) = φ_n^T R_t under the plug-in Markowitz estimate.

    Parameters
    ----------
    returns : (n, d) matrix of historical returns
    phi_markowitz : (d,) plug-in Markowitz portfolio weights
    confidence : 1 - δ₀, target confidence level

    Returns
    -------
    δ : robustness parameter (scalar > 0)
    """
    n = returns.shape[0]

    # Portfolio returns under plug-in estimate
    port_returns = returns @ phi_markowitz

    # Newey-West long-run variance
    lags = int(np.floor(n ** (1 / 3)))
    lr_var = newey_west_variance(port_returns, lags)

    # Normal quantile
    z = stats.norm.ppf(confidence)

    # δ calibration: δ ~ z² · Υ / n
    delta = (z ** 2) * lr_var / n

    # Ensure δ > 0 (numerical safety)
    delta = max(delta, 1e-10)

    return delta


# ============================================================
# α_bar Calibration (Proposition 1)
# ============================================================

def compute_alpha_bar(
    returns: np.ndarray,
    phi_markowitz: np.ndarray,
    delta: float,
    confidence: float = 0.95,
) -> float:
    """
    Calibrate α_bar so that the true optimal portfolio φ* is in the
    DRMV feasible set with probability ≥ (1 - ε).

    From BCZ Proposition 1:
        α_bar = μ_n^T φ_n - z_{1-ε} · σ_LR/√n - √δ · ||φ_n||_2

    This ensures the constraint E_P[φ^T R] ≥ α_bar + √δ ||φ||_2
    is satisfied by the true optimal with high probability.

    Parameters
    ----------
    returns : (n, d) matrix of historical returns
    phi_markowitz : (d,) plug-in Markowitz weights
    delta : robustness parameter (from RWPI)
    confidence : 1 - ε

    Returns
    -------
    α_bar : minimum acceptable expected return (scalar)
    """
    n = returns.shape[0]
    mu_n = returns.mean(axis=0)

    # Expected return of Markowitz portfolio
    mu_phi = mu_n @ phi_markowitz

    # Long-run variance of portfolio returns
    port_returns = returns @ phi_markowitz
    lags = int(np.floor(n ** (1 / 3)))
    lr_var = newey_west_variance(port_returns, lags)
    se = np.sqrt(lr_var / n)

    # Robustness penalty
    phi_norm = np.linalg.norm(phi_markowitz, 2)
    penalty = np.sqrt(delta) * phi_norm

    # Normal quantile
    z = stats.norm.ppf(confidence)

    # α_bar: lower bound that accommodates estimation error + robustness
    alpha_bar = mu_phi - z * se - penalty

    return alpha_bar


# ============================================================
# Theorem 1: DRMV SOCP Solver (p = 2)
# ============================================================

def solve_drmv(
    mu: np.ndarray,
    Sigma: np.ndarray,
    delta: float,
    alpha_bar: float,
    allow_short: bool = True,
    max_leverage: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Solve the DRMV optimization (BCZ Theorem 1, p=2):

        min  (√(φ^T Σ φ) + √δ · ||φ||_2)²
        s.t. φ^T 1 = 1
             φ^T μ - √δ · ||φ||_2 ≥ α_bar

    Equivalent SOCP formulation (minimizing the square root):
        min  t1 + √δ · t2
        s.t. ||Σ^{1/2} φ|| ≤ t1       (SOC)
             ||φ|| ≤ t2                 (SOC)
             φ^T μ - √δ · t2 ≥ α_bar   (linear after SOC substitution)
             φ^T 1 = 1
             t1, t2 ≥ 0

    Parameters
    ----------
    mu : (d,) sample mean return vector
    Sigma : (d, d) sample covariance matrix
    delta : robustness parameter (> 0)
    alpha_bar : minimum worst-case expected return
    allow_short : if False, add φ ≥ 0
    max_leverage : if set, constrain ||φ||_1 ≤ max_leverage

    Returns
    -------
    Optimal robust portfolio weights φ_R, or None if infeasible.
    """
    d = len(mu)
    sqrt_delta = np.sqrt(delta)

    # Cholesky-like decomposition for Σ (handle near-singular cases)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    eigvals = np.maximum(eigvals, 1e-10)
    Sigma_sqrt = eigvecs @ np.diag(np.sqrt(eigvals))  # (d, d): Sigma_sqrt @ Sigma_sqrt.T = Sigma

    phi = cp.Variable(d)

    # Objective: minimize √(φ^T Σ φ) + √δ · ||φ||_2
    # Both terms are convex norms, sum of norms is convex
    obj = cp.norm2(Sigma_sqrt.T @ phi) + sqrt_delta * cp.norm2(phi)

    # Constraints
    constraints = [
        cp.sum(phi) == 1,
        phi @ mu - sqrt_delta * cp.norm2(phi) >= alpha_bar,
    ]

    if not allow_short:
        constraints.append(phi >= 0)

    if max_leverage is not None:
        constraints.append(cp.norm1(phi) <= max_leverage)

    prob = cp.Problem(cp.Minimize(obj), constraints)

    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
        if prob.status in ("optimal", "optimal_inaccurate"):
            return phi.value
        return None
    except cp.SolverError:
        return None


# ============================================================
# Full DRMV Pipeline
# ============================================================

def drmv_pipeline(
    returns: np.ndarray,
    target_return: float,
    confidence_delta: float = 0.95,
    confidence_alpha: float = 0.95,
    allow_short: bool = True,
    max_leverage: Optional[float] = None,
) -> dict:
    """
    Complete DRMV pipeline following BCZ "Menu" (Section 4):
    1. Estimate μ_n, Σ_n
    2. Solve Markowitz for plug-in φ_n
    3. RWPI → δ
    4. Proposition 1 → α_bar
    5. Solve Theorem 1 → φ_R

    Parameters
    ----------
    returns : (n, d) historical return matrix
    target_return : monthly target return for Markowitz (ρ/12)
    confidence_delta : confidence level for δ calibration
    confidence_alpha : confidence level for α_bar calibration
    allow_short : allow short selling
    max_leverage : leverage constraint

    Returns
    -------
    Dictionary with all intermediate and final results.
    """
    from .markowitz import solve_markowitz, solve_min_variance

    n, d = returns.shape
    mu_n = returns.mean(axis=0)
    Sigma_n = np.cov(returns.T, ddof=1)

    # Regularize Sigma if near-singular
    min_eigval = np.linalg.eigvalsh(Sigma_n).min()
    if min_eigval < 1e-8:
        Sigma_n += 1e-6 * np.eye(d)

    # Step 1: Markowitz plug-in estimate
    phi_markowitz = solve_markowitz(
        mu_n, Sigma_n, target_return,
        allow_short=allow_short, max_leverage=max_leverage
    )

    # Fallback to min-variance if target return is infeasible
    if phi_markowitz is None:
        phi_markowitz = solve_min_variance(
            Sigma_n, allow_short=allow_short, max_leverage=max_leverage
        )

    if phi_markowitz is None:
        return {"status": "failed", "reason": "Markowitz infeasible"}

    # Step 2: RWPI → δ
    delta = compute_delta_rwpi(returns, phi_markowitz, confidence_delta)

    # Step 3: α_bar
    alpha_bar = compute_alpha_bar(returns, phi_markowitz, delta, confidence_alpha)

    # Step 4: Solve DRMV (Theorem 1)
    phi_drmv = solve_drmv(
        mu_n, Sigma_n, delta, alpha_bar,
        allow_short=allow_short, max_leverage=max_leverage
    )

    if phi_drmv is None:
        # Relax α_bar if infeasible
        alpha_bar_relaxed = alpha_bar * 0.5
        phi_drmv = solve_drmv(
            mu_n, Sigma_n, delta, alpha_bar_relaxed,
            allow_short=allow_short, max_leverage=max_leverage
        )

    return {
        "status": "success" if phi_drmv is not None else "drmv_infeasible",
        "phi_markowitz": phi_markowitz,
        "phi_drmv": phi_drmv,
        "mu_n": mu_n,
        "Sigma_n": Sigma_n,
        "delta": delta,
        "alpha_bar": alpha_bar,
        "n_samples": n,
        "n_assets": d,
    }


def solve_drmv_fixed_delta(
    mu: np.ndarray,
    Sigma: np.ndarray,
    delta: float,
    target_return: float,
    allow_short: bool = True,
    max_leverage: Optional[float] = None,
) -> Optional[np.ndarray]:
    """
    Solve DRMV with a user-specified fixed δ and simple α_bar = target_return - penalty.
    Useful for sensitivity analysis (varying δ manually).
    """
    d = len(mu)
    sqrt_delta = np.sqrt(delta)

    # Simple α_bar: target minus robustness penalty (using equal-weight norm as proxy)
    phi_eq_norm = np.linalg.norm(np.ones(d) / d)
    alpha_bar = target_return - sqrt_delta * phi_eq_norm

    return solve_drmv(mu, Sigma, delta, alpha_bar, allow_short, max_leverage)


if __name__ == "__main__":
    np.random.seed(42)

    # Synthetic test
    d = 9
    n = 120
    mu_true = np.random.randn(d) * 0.005 + 0.008
    L = np.random.randn(d, d) * 0.05
    Sigma_true = L @ L.T + 0.01 * np.eye(d)
    returns = np.random.multivariate_normal(mu_true, Sigma_true, size=n)

    print("=== DRMV Pipeline Test ===")
    result = drmv_pipeline(
        returns,
        target_return=0.008,
        confidence_delta=0.95,
        confidence_alpha=0.95,
    )

    print(f"Status: {result['status']}")
    print(f"δ (RWPI): {result['delta']:.6f}")
    print(f"α_bar: {result['alpha_bar']:.6f}")
    print(f"Markowitz weights: {np.round(result['phi_markowitz'], 3)}")
    if result['phi_drmv'] is not None:
        print(f"DRMV weights:      {np.round(result['phi_drmv'], 3)}")
        print(f"Markowitz leverage: {np.sum(np.abs(result['phi_markowitz'])):.2f}")
        print(f"DRMV leverage:      {np.sum(np.abs(result['phi_drmv'])):.2f}")
