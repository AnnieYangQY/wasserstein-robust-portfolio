"""
Visualization module for DRMV project.
Generates all figures for the report (Section 5 deep analysis).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

FIGURES_DIR = Path("results/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.5,
})

COLORS = {
    "1/N Equal Weight": "#7f8c8d",
    "Markowitz": "#e74c3c",
    "DRMV": "#2980b9",
    "DRMV (fixed δ)": "#8e44ad",
    "SPY": "#2ecc71",
}


def plot_cumulative_returns(
    returns_dict: dict[str, pd.Series],
    title: str = "Cumulative Returns",
    filename: str = "cumulative_returns.png",
    vlines: dict = None,
):
    """Plot cumulative return curves for all strategies."""
    fig, ax = plt.subplots(figsize=(14, 7))

    for name, rets in returns_dict.items():
        cum = (1 + rets).cumprod()
        color = COLORS.get(name, "#333333")
        ax.plot(cum.index, cum.values, label=name, color=color)

    if vlines:
        for label, date in vlines.items():
            ax.axvline(pd.Timestamp(date), color="gray", ls="--", alpha=0.5)
            ax.text(pd.Timestamp(date), ax.get_ylim()[1] * 0.95, label,
                    rotation=90, fontsize=9, alpha=0.7, va="top")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Cumulative Return (Growth of $1)")
    ax.set_xlabel("")
    ax.legend(loc="upper left", framealpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / filename}")


def plot_drawdowns(
    returns_dict: dict[str, pd.Series],
    title: str = "Drawdown Comparison",
    filename: str = "drawdowns.png",
):
    """Plot drawdown curves."""
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, rets in returns_dict.items():
        cum = (1 + rets).cumprod()
        running_max = cum.cummax()
        dd = cum / running_max - 1
        color = COLORS.get(name, "#333333")
        ax.fill_between(dd.index, dd.values, 0, alpha=0.15, color=color)
        ax.plot(dd.index, dd.values, label=name, color=color, alpha=0.8)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("")
    ax.legend(loc="lower left", framealpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / filename}")


def plot_delta_timeseries(
    delta_series: pd.Series,
    title: str = "RWPI δ Over Time",
    filename: str = "delta_timeseries.png",
):
    """Plot δ time series with market events annotated."""
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(delta_series.index, delta_series.values, color="#2980b9", linewidth=1.5)
    ax.fill_between(delta_series.index, delta_series.values, alpha=0.2, color="#2980b9")

    events = {
        "2008-09-15": "Lehman\nBrothers",
        "2020-03-01": "COVID\nCrash",
        "2022-03-01": "Fed Rate\nHikes",
    }
    for date, label in events.items():
        ts = pd.Timestamp(date)
        if ts >= delta_series.index[0] and ts <= delta_series.index[-1]:
            ax.axvline(ts, color="red", ls="--", alpha=0.5)
            ax.text(ts, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 0 else delta_series.max() * 0.85,
                    label, fontsize=9, ha="center", color="red")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("δ (Robustness Parameter)")
    ax.set_xlabel("")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / filename}")


def plot_weights_heatmap(
    weights_df: pd.DataFrame,
    title: str = "Portfolio Weights Over Time",
    filename: str = "weights_heatmap.png",
):
    """Heatmap of portfolio weights over time."""
    fig, ax = plt.subplots(figsize=(14, 6))

    # Resample to quarterly for readability
    w_quarterly = weights_df.resample("QE").last()

    im = ax.imshow(w_quarterly.T.values, aspect="auto", cmap="RdBu_r",
                   vmin=-0.5, vmax=0.8)

    ax.set_yticks(range(len(w_quarterly.columns)))
    ax.set_yticklabels(w_quarterly.columns)

    # X-axis: show year labels
    n_quarters = len(w_quarterly)
    tick_pos = list(range(0, n_quarters, 4))
    tick_labels = [w_quarterly.index[i].strftime("%Y") for i in tick_pos if i < n_quarters]
    ax.set_xticks(tick_pos[:len(tick_labels)])
    ax.set_xticklabels(tick_labels)

    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Weight", shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / filename}")


def plot_delta_sensitivity(
    mu: np.ndarray,
    Sigma: np.ndarray,
    target_monthly: float,
    filename: str = "delta_sensitivity.png",
):
    """
    δ sensitivity analysis: vary δ and show effect on portfolio properties.
    Figure 1 & 2 from plan Section 5.1.
    """
    from .drmv import solve_drmv_fixed_delta

    d = len(mu)
    deltas = np.logspace(-6, 0, 30)

    sharpes = []
    vols = []
    leverages = []
    max_weights = []
    norm2s = []

    for delta in deltas:
        w = solve_drmv_fixed_delta(mu, Sigma, delta, target_monthly)
        if w is not None:
            port_vol = np.sqrt(w @ Sigma @ w) * np.sqrt(12)
            port_ret = (w @ mu) * 12
            sr = (port_ret - 0.02) / port_vol if port_vol > 0 else 0
            sharpes.append(sr)
            vols.append(port_vol * 100)
            leverages.append(np.sum(np.abs(w)))
            max_weights.append(np.max(np.abs(w)))
            norm2s.append(np.linalg.norm(w))
        else:
            sharpes.append(np.nan)
            vols.append(np.nan)
            leverages.append(np.nan)
            max_weights.append(np.nan)
            norm2s.append(np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].semilogx(deltas, sharpes, "b-o", markersize=3)
    axes[0, 0].set_xlabel("δ")
    axes[0, 0].set_ylabel("Sharpe Ratio")
    axes[0, 0].set_title("δ vs Sharpe Ratio")
    axes[0, 0].axhline(y=sharpes[0] if not np.isnan(sharpes[0]) else 0,
                        color="red", ls="--", alpha=0.5, label="δ→0 (Markowitz)")

    axes[0, 1].semilogx(deltas, vols, "r-o", markersize=3)
    axes[0, 1].set_xlabel("δ")
    axes[0, 1].set_ylabel("Annualized Volatility (%)")
    axes[0, 1].set_title("δ vs Portfolio Volatility")

    axes[1, 0].semilogx(deltas, leverages, "g-o", markersize=3)
    axes[1, 0].set_xlabel("δ")
    axes[1, 0].set_ylabel("Leverage (Σ|φᵢ|)")
    axes[1, 0].set_title("δ vs Leverage")
    axes[1, 0].axhline(1.0, color="gray", ls="--", alpha=0.5, label="No leverage")

    axes[1, 1].semilogx(deltas, norm2s, "m-o", markersize=3)
    axes[1, 1].set_xlabel("δ")
    axes[1, 1].set_ylabel("||φ||₂")
    axes[1, 1].set_title("δ vs L2 Norm (Shrinkage toward 1/N)")
    eq_norm = 1.0 / np.sqrt(d)
    axes[1, 1].axhline(eq_norm, color="gray", ls="--", alpha=0.5, label=f"Equal weight ({eq_norm:.3f})")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    fig.suptitle("δ Sensitivity Analysis (L2 Shrinkage Effect)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / filename}")


def plot_crisis_windows(
    returns_dict: dict[str, pd.Series],
    filename: str = "crisis_windows.png",
):
    """Plot cumulative returns during three crisis windows."""
    windows = {
        "2008 GFC": ("2007-07-01", "2009-06-30"),
        "2020 COVID": ("2020-01-01", "2020-12-31"),
        "2022 Rate Hikes": ("2022-01-01", "2023-06-30"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, (crisis_name, (start, end)) in enumerate(windows.items()):
        ax = axes[idx]
        for name, rets in returns_dict.items():
            window_rets = rets[(rets.index >= start) & (rets.index <= end)]
            if len(window_rets) == 0:
                continue
            cum = (1 + window_rets).cumprod()
            color = COLORS.get(name, "#333333")
            ax.plot(cum.index, cum.values, label=name, color=color)

        ax.axhline(1.0, color="black", ls="-", alpha=0.3)
        ax.set_title(crisis_name, fontsize=13, fontweight="bold")
        ax.set_ylabel("Growth of $1")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=45)
        if idx == 0:
            ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Performance During Crisis Windows", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / filename}")


def plot_metrics_comparison(
    in_sample_metrics: pd.DataFrame,
    out_sample_metrics: pd.DataFrame,
    filename: str = "metrics_comparison.png",
):
    """Bar chart comparing key metrics in-sample vs out-of-sample."""
    key_metrics = ["Sharpe Ratio", "Max Drawdown (%)", "Sortino Ratio", "95% CVaR (monthly %)"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, metric in enumerate(key_metrics):
        ax = axes[idx // 2, idx % 2]
        strategies = in_sample_metrics.columns.tolist()
        x = np.arange(len(strategies))
        width = 0.35

        vals_in = [in_sample_metrics.loc[metric, s] for s in strategies]
        vals_out = [out_sample_metrics.loc[metric, s] if s in out_sample_metrics.columns else 0 for s in strategies]

        ax.bar(x - width / 2, vals_in, width, label="In-Sample", color="#3498db", alpha=0.8)
        ax.bar(x + width / 2, vals_out, width, label="Out-of-Sample", color="#e67e22", alpha=0.8)

        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=30, ha="right", fontsize=9)
        ax.legend(fontsize=9)

    fig.suptitle("In-Sample vs Out-of-Sample Performance", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {FIGURES_DIR / filename}")


def generate_all_figures():
    """Generate all report figures from saved results."""
    print("Loading saved results...")
    all_rets = pd.read_csv("results/tables/all_returns.csv", index_col=0, parse_dates=True)
    delta_hist = pd.read_csv("results/tables/delta_history.csv", index_col=0, parse_dates=True).squeeze()
    drmv_weights = pd.read_csv("results/tables/drmv_weights.csv", index_col=0, parse_dates=True)
    markowitz_weights = pd.read_csv("results/tables/markowitz_weights.csv", index_col=0, parse_dates=True)

    returns_dict = {col: all_rets[col] for col in all_rets.columns}

    # Market events for annotation
    events = {
        "GFC": "2008-09-15",
        "COVID": "2020-03-11",
        "Rate Hikes": "2022-03-16",
    }

    print("\nGenerating figures...")

    # 1. Full period cumulative returns
    plot_cumulative_returns(returns_dict, "Cumulative Returns (Full Period 2008–2025)",
                           "fig1_cumulative_returns.png", events)

    # 2. Drawdowns
    plot_drawdowns(returns_dict, "Drawdown Comparison (Full Period)",
                   "fig2_drawdowns.png")

    # 3. Delta time series
    delta_clean = delta_hist.dropna()
    if len(delta_clean) > 0:
        plot_delta_timeseries(delta_clean, "RWPI δ Time Series",
                             "fig3_delta_timeseries.png")

    # 4. Weights heatmap (DRMV vs Markowitz)
    plot_weights_heatmap(drmv_weights, "DRMV Portfolio Weights",
                         "fig4a_drmv_weights.png")
    plot_weights_heatmap(markowitz_weights, "Markowitz Portfolio Weights",
                         "fig4b_markowitz_weights.png")

    # 5. Crisis windows
    plot_crisis_windows(returns_dict, "fig5_crisis_windows.png")

    # 6. δ sensitivity analysis (using in-sample statistics)
    from .data import download_prices, compute_monthly_returns, SECTOR_ETFS, split_sample
    prices = download_prices(list(SECTOR_ETFS.keys()))
    rets_full = compute_monthly_returns(prices)
    in_sample, _ = split_sample(rets_full)
    mu_n = in_sample.values.mean(axis=0)
    Sigma_n = np.cov(in_sample.values.T, ddof=1)
    plot_delta_sensitivity(mu_n, Sigma_n, 0.10 / 12, "fig6_delta_sensitivity.png")

    # 7. Metrics comparison bar chart
    df_in = pd.read_csv("results/tables/in_sample_metrics.csv", index_col=0)
    df_out = pd.read_csv("results/tables/out_sample_metrics.csv", index_col=0)
    plot_metrics_comparison(df_in, df_out, "fig7_metrics_comparison.png")

    print("\nAll figures generated!")


if __name__ == "__main__":
    generate_all_figures()
