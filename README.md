<div align="center">

# Taming Estimation Error in Portfolio Optimization

**A study of distributionally robust portfolios and the risk of estimated inputs.**

`Wasserstein distance · Portfolio optimization · Backtesting`

[Research question](#research-question) · [Results](#results) · [Run](#running-the-code)

</div>

---

A replication and empirical study of Wasserstein distributionally robust mean-variance (DRMV) portfolio selection. The project compares classical mean-variance optimization with robust portfolios and simple benchmarks using nine SPDR sector ETFs.

> **At a glance:** Compare a Wasserstein-robust approach with classical mean-variance portfolios and simple benchmarks using nine sector ETFs. The results show a trade-off between returns and risk in the reported sample.

## Research question

Mean-variance portfolios rely on estimated returns and covariances, so their weights can be unstable. This study asks whether distributional robustness can improve portfolio risk control. It follows the framework of Blanchet, Chen and Zhou, using a Wasserstein ambiguity set around the empirical distribution. With a squared Euclidean transport cost, the implemented second-order cone formulation adds an L2 penalty to the portfolio risk and return constraint.

For portfolio weights $w$, sample mean $\mu$ and covariance $\Sigma$, the implementation minimizes

$$\sqrt{w^T\Sigma w} + \sqrt{\delta}\lVert w\rVert_2$$

subject to $\mathbf{1}^T w=1$ and $w^T\mu-\sqrt{\delta}\lVert w\rVert_2\geq\bar\alpha$. The ambiguity parameter $\delta$ is estimated using a **simplified scalar** robust Wasserstein profile inference procedure and a Newey–West long-run variance estimate, not the full multivariate calibration from the original research.

## Data and experiment

- Monthly returns for XLK, XLF, XLV, XLP, XLY, XLE, XLI, XLU and XLB, with SPY as a broad-market benchmark.
- Data period: 2006–2025. The in-sample period is 2006–2015, with the first simulated trade after 24 months of training; 2016–2025 is out of sample.
- Monthly rebalancing with an expanding estimation window; target annual return of 10% and 2% annual risk-free rate for performance metrics.
- Compared strategies: equal-weight, Markowitz, rolling-δ DRMV, fixed-δ DRMV and SPY. The optimized portfolios permit short selling without an explicit leverage cap.

## Results

The following numbers are from the saved report results for 2016–2025; they are descriptive, not guarantees of future performance.

| Metric | Equal-weight | Markowitz | DRMV | DRMV fixed δ | SPY |
|---|---:|---:|---:|---:|---:|
| Annualized return | 12.8% | 8.4% | 9.1% | 10.4% | 14.8% |
| Annualized volatility | 14.8% | 12.1% | 12.0% | 11.9% | 15.1% |
| Sharpe ratio | 0.73 | 0.53 | 0.60 | 0.71 | 0.85 |
| Maximum drawdown | −23.6% | −12.6% | −13.6% | −12.7% | −23.9% |
| Monthly 95% CVaR | −9.5% | −6.9% | −6.8% | −6.6% | −9.2% |

Rolling DRMV had a smaller drawdown than equal-weight and SPY, but lower return and Sharpe ratio. It did not improve maximum drawdown over Markowitz in this sample. The report also records out-of-sample excess kurtosis of 0.12 for rolling DRMV versus 1.54 for equal-weight, and monthly turnover of 3.8% versus 5.2% for Markowitz.

![Cumulative returns](results/figures/fig1_cumulative_returns.png)

<p align="center"><sub>Cumulative performance across the compared strategies; historical results do not guarantee future outcomes.</sub></p>

![Drawdowns](results/figures/fig2_drawdowns.png)

<p align="center"><sub>Drawdowns show the path and depth of losses from previous portfolio peaks.</sub></p>

## Limitations

The short-selling and volatility differences between optimized portfolios and long-only benchmarks confound attribution of the drawdown improvement. The simplified calibration does not establish the coverage guarantees of full multivariate RWPI. The implementation applies the simplified SOCP without checking the condition under which the closed-form objective holds. The report does not include formal significance tests, and its crisis windows were selected retrospectively. Transaction costs and market impact are not included. ADF tests and finite sample moments do not prove stationarity, mixing, or finite population fourth moments.

## Running the code

Python 3.10 or newer is recommended. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data
```

The data module downloads adjusted prices through Yahoo Finance and prints diagnostic statistics. To run the strategy engine on freshly downloaded data:

```python
from src.data import download_prices, compute_monthly_returns
from src.backtest import run_all_strategies, split_results_by_period
from src.metrics import metrics_table

returns = compute_monthly_returns(download_prices())
strategies = run_all_strategies(returns)
_, out_of_sample = split_results_by_period(strategies)
print(metrics_table(out_of_sample))
```

`results/tables/` contains the report's saved return series, weights and metrics, including SPY. `python -m src.visualize` regenerates the figures from the saved tables and downloads prices for the sensitivity analysis. Fresh downloads and library versions can change results; the original raw price snapshot and a complete automated pipeline for generating all saved tables were not present in the source folder.

## Project structure

- `src/data.py`: market data and diagnostics
- `src/markowitz.py`, `src/drmv.py`: classical and robust optimization
- `src/backtest.py`, `src/metrics.py`: monthly simulation and performance metrics
- `src/visualize.py`: report figures
- `results/`: saved tables and figures

## References

- Blanchet, J., Chen, L., & Zhou, X. Y. (2022). Distributionally Robust Mean-Variance Portfolio Selection with Wasserstein Distances. *Management Science*, 68(9), 6382–6410.
- Markowitz, H. (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
