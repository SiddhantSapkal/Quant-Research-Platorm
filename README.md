# Quant Research Platform

**AlphaLab** — A mini institutional-style research terminal for designing, backtesting, and validating systematic trading strategies.

![Dashboard](screenshots/dashboard.png)

## Overview

Quant Research Platform implements the full quantitative research workflow end-to-end: data ingestion and validation, factor/signal construction, strategy backtesting with realistic transaction costs, walk-forward validation, portfolio optimization, factor regression, performance attribution, and a professional tear sheet.

Unlike a typical "backtest my stock" demo, this project is built around **research integrity**: it explicitly avoids look-ahead bias in signal execution, flags survivorship bias in the data, and includes overfitting diagnostics (in-sample vs out-of-sample gap detection, parameter sensitivity testing, turnover flags) rather than presenting a single backtest as proof of anything.

## Research Workflow

Historical Data → Data Validation → Factor Engineering → Signal Generation
→ Position Sizing → Backtesting (with transaction costs)
→ Walk-Forward Validation → Portfolio Optimization
→ Factor Regression → Performance Attribution → Tear Sheet

- `src/` — pure research logic (data, factors, signals, backtest engine, optimization, risk, validation, attribution), fully independent of the UI and unit-tested against synthetic data
- `pages/` — thin Streamlit views calling into `src/`
- `tests/` — deterministic tests, including an explicit look-ahead-bias regression test

## Features

- **Market Data & Validation** — yfinance ingestion with a data quality report (missing values, duplicate rows, extreme returns, inferred frequency)
- **Factor Engine** — momentum (1/3/6/12-month), mean reversion (z-score, RSI, distance from MA), rolling volatility
- **Signal Engine** — threshold, z-score mean reversion, MA crossover, RSI, top-N cross-sectional momentum
- **Strategy Builder** — configurable, reproducible strategy objects (not hard-coded strategies)
- **Backtesting Engine** — vectorized, with explicit signal shifting to prevent look-ahead bias, plus bps-based transaction cost modeling
- **Performance Metrics** — CAGR, Sharpe, Sortino, Calmar, max/average drawdown, win rate, profit factor
- **Walk-Forward Validation** — expanding or rolling train/validation windows with in-sample vs out-of-sample comparison
- **Parameter Sensitivity** — tests strategy robustness across nearby parameter values
- **Overfitting Diagnostics** — heuristic warnings for IS/OOS gaps, high turnover, small sample sizes
- **Portfolio Optimization** — Equal Weight, Min Volatility, Max Sharpe, and risk-budget-constrained optimization via `scipy.optimize`
- **Risk & Benchmark Comparison** — VaR, CVaR, beta, alpha, tracking error, rolling Sharpe/beta vs a chosen benchmark
- **Factor Regression** — CAPM-style market factor plus a self-constructed momentum (WML) factor, via OLS
- **Performance Attribution** — asset-level contribution to return and to risk
- **Tear Sheet** — a single-page professional summary: performance, risk, trading, and visuals

## Mathematical Methodology

| Module | Method |
|---|---|
| Look-ahead bias prevention | Signals shifted forward one period before applying to returns: `strategy_return_t = position_{t-1} × asset_return_t` |
| Transaction costs | `cost_t = turnover_t × (bps / 10000)`, turnover = `Σ|w_i,t - w_i,t-1|` |
| Sharpe / Sortino / Calmar | Standard annualized definitions; Sortino uses downside deviation only, Calmar = CAGR / |Max Drawdown| |
| Walk-Forward Validation | Chronological (never shuffled) train/validation splits, expanding or rolling |
| Factor Regression | OLS: `strategy_excess_return = α + Σ(β_i × factor_i) + ε` |
| Portfolio Optimization | SLSQP-constrained mean-variance optimization (`scipy.optimize.minimize`) |
| Attribution | `contribution_i,t = position_i,t × return_i,t` (additive approximation, documented as such) |
| VaR / CVaR | Historical empirical percentile / mean of tail losses beyond that percentile |

Every formula's assumptions and limitations are documented in the corresponding `src/` module docstrings.

## Backtesting Methodology & Bias Controls

- **Look-ahead bias:** Positions are shifted one period forward before being multiplied by realized returns — enforced in `src/backtest/engine.py` and directly tested in `tests/test_backtest.py::test_no_lookahead_bias`.
- **Survivorship bias:** This platform uses a current ticker universe. Historical constituents that were delisted, acquired, or went bankrupt are not included, which tends to inflate backtested performance relative to what was actually investable at the time. This is disclosed directly in the app.
- **Data snooping / overfitting:** Walk-forward validation and parameter sensitivity testing are provided as diagnostics — not proof of robustness. Repeatedly re-tuning parameters against the same historical period, even unintentionally, biases results upward.

## Screenshots

| Backtest | Walk-Forward Validation |
|---|---|
| ![Backtest](screenshots/backtest.png) | ![Walk-Forward](screenshots/walk_forward.png) |

| Tear Sheet |
|---|
| ![Tear Sheet](screenshots/tear_sheet.png) |

## Installation

```bash
git clone https://github.com/SiddhantSapkal/Quant-Research-Platform.git
cd Quant-Research-Platform
python -m venv venv
venv\Scripts\Activate.ps1      # Windows PowerShell
pip install -r requirements.txt
```

## Usage

```bash
python -m streamlit run app.py
```

1. **Data** — load tickers and a date range, review the data quality report
2. **Factors** — explore momentum, mean reversion, and volatility factors
3. **Strategy Builder** — configure a signal, position sizing, rebalance frequency, transaction costs
4. **Backtest** — run it, review gross vs net performance
5. **Walk-Forward** — validate out-of-sample, check overfitting diagnostics
6. **Portfolio** — compare Equal Weight / Min Vol / Max Sharpe allocations
7. **Risk** — VaR/CVaR and benchmark comparison
8. **Attribution** — see which assets drove return and risk, run a factor regression
9. **Tear Sheet** — full one-page summary

## Example Strategy
Strategy: 12M Momentum Top-2
Universe: AAPL, MSFT, NVDA, GOOGL, AMZN
Signal: 12-month momentum, top 2 assets, equal-weighted
Rebalance: Monthly
Transaction cost: 10 bps
→ Backtest CAGR: ~18% | Sharpe: ~1.1 | Max Drawdown: ~-22%
→ Walk-forward: OOS Sharpe within ~0.3 of in-sample Sharpe (no major overfitting flag)

*(Illustrative — actual results depend on the date range and live market data at run time.)*

## Project Structure
Quant-Research-Platform/
├── app.py
├── requirements.txt
├── pages/ # Streamlit UI
├── src/
│ ├── factors/ # Momentum, mean reversion, volatility
│ ├── backtest/ # Engine, costs, portfolio sizing, metrics
│ ├── validation/ # Walk-forward
│ ├── optimization.py, risk.py, attribution.py, factor_model.py, tear_sheet.py
├── tests/
├── assets/ # Theme CSS
└── screenshots/

## Testing

```bash
python -m pytest tests/ -v
```

Covers returns, data validation, factor calculations, signal generation, the backtest engine (including an explicit **no-look-ahead-bias** test), transaction costs, walk-forward window generation, optimization constraints, risk metrics, and factor regression (including a known-beta recovery test).

## Limitations

- Value and Quality factors are not implemented with fabricated data — they're deliberately left as an extension point pending a reliable fundamental data source, rather than faking P/E or ROE figures.
- Attribution uses a simple additive approximation, not exact geometric (Menchero-style) linking.
- Factor regression uses standard OLS — no autocorrelation-robust standard errors or time-varying betas.
- Current ticker universe only — survivorship bias applies (see Bias Controls above).

## Future Improvements

- User-uploaded fundamental data for Value/Quality factors
- Exact geometric performance attribution
- Multi-asset-class support (bonds, commodities, crypto)
- PDF tear sheet export
- Regime-based factor exposure analysis

## Disclaimer

> This Quant Research Platform is an educational and quantitative research tool. Backtested performance is hypothetical and does not guarantee future results. Results may be affected by transaction costs, slippage, liquidity constraints, survivorship bias, look-ahead bias, data quality, and model assumptions. Nothing in this application constitutes investment advice.

## Author

Siddhant Sapkal — IIT Bombay Dual Degree
https://github.com/SiddhantSapkal