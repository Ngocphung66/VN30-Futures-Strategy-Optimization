## Parameter Optimization and Out-of-Sample Validation of Mean-Reversion Behavior in Vietnamese VN30 Index Futures


## Abstract

This project investigates whether short-term price extremes in **VN30 Index Futures (VN30F1M)** exhibit exploitable mean-reversion behavior. The study uses **37,784 five-minute OHLCV observations** covering January 2023 through December 2025 and evaluates a rule-based strategy combining **Bollinger Bands, RSI, and ATR-based risk management**.

The research follows a three-stage design:

1. Establish a baseline using fixed parameters on the 2023 in-sample period.
2. Conduct 100 Optuna trials across multiple timeframes and indicator settings using only in-sample data.
3. Freeze the selected parameters and evaluate them on an untouched 2024–2025 out-of-sample period.

Optimization substantially improved in-sample results and reduced out-of-sample downside. Relative to the default OOS benchmark, the optimized configuration increased Sharpe by **0.53 points**, improved win rate by **9.79 percentage points**, reduced maximum drawdown by approximately **50.23%**, and reduced total loss by approximately **87.12%**. However, optimized OOS performance remained slightly negative, indicating that parameter tuning improved risk control but did not establish a consistently profitable trading edge.

The main contribution is therefore not a claim of a production-ready strategy, but a transparent empirical examination of **parameter sensitivity, timeframe dependence, overfitting risk, and market-regime instability in Vietnamese index futures**.

---

## Introduction

Vietnam's derivatives market is concentrated around the VN30 index futures contract, where intraday price behavior is shaped by leverage, contract rollover, liquidity concentration, trading-session structure, and changing volatility regimes.

This project studies whether large deviations from a short-term moving average are followed by price reversals. The central hypothesis is that when VN30 Futures becomes statistically stretched and momentum reaches an extreme, price may revert toward its recent mean.

Rather than evaluating only one configuration, the project examines:

- Whether mean-reversion behavior varies across **5-minute, 15-minute, 30-minute, and 60-minute** horizons.
- Whether optimized parameters generalize from 2023 to the unseen 2024–2025 period.
- How optimization changes trade frequency, win rate, drawdown, return, and risk-adjusted performance.
- Whether strong in-sample improvement persists after strict temporal separation.
- What the selected parameters reveal about noise, volatility, and signal persistence in VN30 Futures.

---

## Research Questions

1. Do Bollinger Band and RSI extremes contain short-term mean-reversion information in VN30 Futures?
2. Which timeframe provides the most stable balance between signal frequency and market noise?
3. Can data-driven parameter optimization improve risk-adjusted performance without producing excessive overfitting?
4. Does the optimized configuration remain effective in an unseen market period?
5. What do changes in trade frequency, Sharpe ratio, and drawdown reveal about the structure of the Vietnamese derivatives market?

---

## Trading Hypothesis

The strategy tests whether price tends to reverse after reaching an extreme relative to its recent distribution.

### Target Market

| Item | Specification |
|---|---|
| Instrument | VN30 Index Futures |
| Symbol | VN30F1M |
| Source frequency | 5-minute OHLCV |
| Baseline timeframe | 15 minutes |
| Tested timeframes | 5m, 15m, 30m, 60m |
| Strategy type | Mean reversion |
| Position size | 1 contract |
| Overnight positions | Not allowed |

### Long Signal

A long signal is generated when:

- Closing price is below the lower Bollinger Band.
- RSI is less than or equal to the oversold threshold.

### Short Signal

A short signal is generated when:

- Closing price is above the upper Bollinger Band.
- RSI is greater than or equal to the overbought threshold.

### Execution Rules

- Signals are executed at the **next bar's open** to reduce look-ahead bias.
- Take-profit and stop-loss levels are determined using ATR at signal time.
- Positions are closed at the end of the trading session.
- If both TP and SL are reached within the same OHLC bar, the backtest applies the conservative assumption that the stop-loss is hit first.
- Transaction fees and price slippage are included.

---

## Data

### Dataset

The empirical analysis uses:

| Item | Value |
|---|---:|
| Raw observations | 37,784 five-minute bars |
| In-sample period | 2023-01-01 to 2023-12-31 |
| Out-of-sample period | 2024-01-01 to 2026-01-01 |
| Market sessions | 08:45–11:30 and 13:00–14:45 |
| Base symbol | VN30F1M |

The pipeline can either:

- Read `VN30F1M_5m_data.csv` from the same directory as `main.py`; or
- Download five-minute data from DNSE Entrade's publicly accessible chart endpoint when the local file is unavailable.

### Expected CSV Format

```csv
timestamp,Open,High,Low,Close,Volume
2023-01-03 08:45:00,1025.5,1027.0,1024.8,1026.2,1520
```

### Data Processing

The one-file pipeline performs the following steps:

- Standardizes column names and timestamps.
- Removes duplicate and invalid OHLC observations.
- Filters observations to Vietnamese derivatives trading sessions.
- Separates morning and afternoon sessions.
- Resamples five-minute bars to 15m, 30m, and 60m without creating bars across the lunch break.
- Calculates Bollinger Bands, RSI, and ATR.
- Generates data-quality diagnostics before backtesting.

---

## Research Design

### 1. In-Sample Baseline Backtest

The baseline evaluates a fixed strategy configuration on 2023 data.

```json
{
  "timeframe": "15min",
  "bb_period": 20,
  "bb_std": 1.8,
  "rsi_period": 13,
  "rsi_oversold": 30,
  "rsi_overbought": 70,
  "atr_period": 14,
  "tp_atr": 4.0,
  "sl_atr": 1.0,
  "max_holding_bars": 8
}
```

This stage provides the reference performance before parameter tuning.

### 2. Parameter Optimization

The model uses **Optuna with a TPE sampler** to conduct 100 trials using only the 2023 in-sample period.

#### Search Space

| Parameter | Search Range |
|---|---|
| Timeframe | 5m, 15m, 30m, 60m |
| BB period | 10–40 |
| BB standard deviation | 1.2–3.0 |
| RSI period | 7–21 |
| RSI oversold | 15–40 |
| RSI overbought | 60–85 |
| ATR period | 7–28 |
| TP multiplier | 1.5–6.0 ATR |
| SL multiplier | 0.5–3.0 ATR |
| Maximum holding period | 4–24 bars |

Trials generating fewer than 15 trades are pruned.

#### Objective Function

The optimization score balances risk-adjusted return, drawdown, and minimum strategy activity:

\[
\text{Score}
=
\text{Sharpe}
-
2 \times |\text{Max Drawdown}|
+
0.08 \times \log(1+\text{Number of Trades})
\]

Sharpe ratio remains the central component, while drawdown is penalized and a modest trade-count bonus discourages inactive parameter combinations.

### 3. Out-of-Sample Validation

After optimization, the selected parameter set is frozen and tested on the untouched period from January 2024 through December 2025.

The out-of-sample period is not used for:

- Parameter selection.
- Trial pruning.
- Threshold adjustment.
- Model re-ranking.

The default strategy is also evaluated on the same OOS period as a transparent benchmark.

---

## Implementation

The complete research process is contained in a single Python file.

### Repository Structure

```text
.
├── main.py
├── README.md
├── VN30F1M_5m_data.csv          # Optional; downloaded automatically if absent
└── VN30_research_outputs/       # Generated after execution
    ├── figures/
    ├── tables/
    ├── research_report.md
    └── research_summary.json
```

### Requirements

- Python 3.10 or later
- NumPy
- pandas
- requests
- matplotlib
- Optuna

Missing Python packages are installed automatically by `main.py`. Manual installation can also be performed with:

```bash
pip install numpy pandas requests matplotlib optuna
```

### Run the Full Research Pipeline

```bash
python main.py
```

The script will:

1. Load or download VN30F1M five-minute data.
2. Validate and resample the data.
3. Run the 2023 baseline backtest.
4. conduct 100 Optuna trials on 2023.
5. Run optimized in-sample evaluation.
6. Run default and optimized out-of-sample backtests.
7. Export metrics, trades, equity curves, parameters, and visualizations.

### Optional Commands

Use a custom CSV:

```bash
python main.py --data path/to/VN30F1M_5m_data.csv
```

Force the script to download the dataset again:

```bash
python main.py --force-download
```

Change the number of optimization trials:

```bash
python main.py --trials 200
```

Run a synthetic smoke test:

```bash
python main.py --demo --trials 10
```

Synthetic results are for technical validation only and must not be interpreted as empirical market evidence.

---

## Best Parameters

The 100-trial optimization selected the following configuration:

```json
{
  "timeframe": "60min",
  "bb_period": 39,
  "bb_std": 1.2,
  "rsi_period": 11,
  "rsi_oversold": 28,
  "rsi_overbought": 76,
  "atr_period": 23,
  "tp_atr": 4.5,
  "sl_atr": 1.25,
  "max_holding_bars": 23
}
```

### Parameter Interpretation

The selected configuration suggests several features of the sample:

- **60-minute bars:** Aggregation may reduce microstructure noise and false signals present at shorter intraday horizons.
- **Long BB window of 39 bars:** Extremes are measured relative to a broader price history rather than a short local average.
- **Narrow 1.2-standard-deviation band:** Signals are generated more frequently at statistically moderate deviations, but only when confirmed by asymmetric RSI thresholds.
- **RSI thresholds of 28/76:** The optimized short-side threshold is more extreme than the long-side threshold, suggesting possible directional asymmetry.
- **ATR period of 23:** Risk limits respond to a slower estimate of market volatility.
- **23-bar holding limit:** The selected mean-reversion horizon is materially longer than the eight-bar baseline limit.
- **TP/SL ratio of 4.5/1.25:** The system accepts a relatively low hit rate in exchange for asymmetric payoff potential.

These interpretations are sample-dependent and should not be treated as permanent structural properties of VN30 Futures without further validation.

---

## In-Sample Backtesting

### Results

| Metric | Baseline IS | Optimized IS | Change |
|---|---:|---:|---:|
| Total return | -14.51% | 4.64% | +19.14 pp |
| Win rate | 31.73% | 53.62% | +21.90 pp |
| Sharpe ratio | -2.276 | 1.096 | +3.371 |
| Maximum drawdown | -15.23% | -3.67% | 11.56 pp lower |
| Total trades | 249 | 69 | -180 |

Optimization converted a materially negative in-sample result into a positive one. However, the number of trades fell by approximately 72%, showing that much of the improvement came from increased selectivity.

![In-sample equity comparison](VN30_research_outputs/figures/01_in_sample_equity_comparison.png)

---

## Out-of-Sample Backtesting

### Results

| Metric | Default OOS | Optimized OOS | Improvement |
|---|---:|---:|---:|
| Total return | -11.88% | -1.53% | +10.35 pp |
| Win rate | 32.71% | 42.50% | +9.79 pp |
| Sharpe ratio | -0.574 | -0.048 | +0.526 |
| Maximum drawdown | -17.93% | -8.92% | 9.01 pp lower |
| Total trades | 483 | 120 | -363 |

### Relative Improvement

- OOS total loss was reduced by approximately **87.12%**.
- Maximum drawdown was reduced by approximately **50.23%**.
- Sharpe ratio increased by **0.53 points**.
- Win rate increased by **9.79 percentage points**.
- Trade frequency declined by approximately **75.16%**.

![Out-of-sample equity comparison](VN30_research_outputs/figures/02_out_of_sample_equity_comparison.png)

![Out-of-sample drawdown comparison](VN30_research_outputs/figures/03_out_of_sample_drawdown_comparison.png)

![Performance metrics comparison](VN30_research_outputs/figures/04_performance_metrics_comparison.png)

---

## Optimization Analysis

The generated research outputs include:

- Optimization history across all completed trials.
- Parameter-importance estimates.
- Complete Optuna trial records.
- Equity and trade-level records for all four evaluation stages.
- OOS trade P&L distributions.

![Optuna optimization history](VN30_research_outputs/figures/05_optuna_optimization_history.png)

![Optuna parameter importance](VN30_research_outputs/figures/06_optuna_parameter_importance.png)

![OOS trade P&L distribution](VN30_research_outputs/figures/07_oos_trade_pnl_distribution.png)

---

## Main Findings

### 1. Timeframe Selection Was Economically Important

The optimizer selected the 60-minute timeframe instead of the 15-minute baseline. This suggests that shorter intraday bars may contain substantial noise and generate a high number of low-quality mean-reversion signals.

### 2. Optimization Increased Selectivity

The optimized strategy generated:

- 69 versus 249 trades in-sample.
- 120 versus 483 trades out-of-sample.

The improvement was therefore associated with rejecting more potential setups rather than simply increasing the number of trades.

### 3. Risk Control Improved More Than Profitability

Out-of-sample optimization:

- Halved maximum drawdown.
- Reduced total loss by more than 87%.
- Brought Sharpe close to zero.
- Increased win rate by almost 10 percentage points.

However, optimized OOS return and Sharpe remained slightly negative. The evidence therefore supports improved downside control, not a claim of robust profitability.

### 4. Strong In-Sample Performance Did Not Fully Generalize

The optimized configuration achieved an in-sample Sharpe of 1.096 but an OOS Sharpe of -0.048. This deterioration indicates:

- Parameter sensitivity.
- Market-regime change.
- Potential overfitting.
- Limited stability of fixed technical thresholds.

### 5. Mean Reversion May Be Conditional Rather Than Universal

The results suggest that mean-reversion behavior in VN30 Futures may depend on:

- Volatility regime.
- Timeframe.
- Direction of the trade.
- Distance from contract expiry.
- Intraday liquidity.
- Trend strength and market state.

A fixed indicator configuration is unlikely to perform consistently across all conditions.

---

## Research Limitations

### Public Chart Data

The DNSE Entrade chart endpoint is designed primarily for chart display and does not provide a documented research-data SLA. Data should therefore be cached locally and checked for missing, duplicated, or revised observations.

### Rolling VN30F1M Alias

VN30F1M represents the nearest-expiry contract rather than one fixed futures contract. Contract rollover may introduce discontinuities that affect:

- Returns.
- ATR.
- Bollinger Bands.
- Volatility estimates.
- Signals around expiry.

A stronger extension would download individual contract codes and construct an explicitly documented continuous futures series.

### OHLC Intrabar Ambiguity

Five-minute OHLC bars do not reveal whether the stop-loss or take-profit was reached first when both fall within one bar. The backtest uses a conservative stop-first assumption.

### Transaction-Cost Uncertainty

Results depend on assumptions regarding:

- Commissions.
- Slippage.
- Bid–ask spread.
- Contract multiplier.
- Execution quality.

Actual trading costs may differ across brokers and market conditions.

### Single Temporal Split

The research uses one in-sample and one out-of-sample split. A single split cannot establish robustness across all historical regimes.

### Multiple-Testing Risk

Testing 100 parameter combinations increases the risk of selecting a configuration that benefits from chance. OOS validation reduces this risk but does not remove it completely.

### Missing Market-State Variables

The current model does not include:

- Open interest.
- Basis to the VN30 spot index.
- Order-book imbalance.
- Foreign and proprietary trading flows.
- Expiry proximity.
- Trend or volatility-regime filters.

---

## Future Research

The project can be extended through:

1. **Walk-forward optimization** across multiple market regimes.
2. **Purged or embargoed time-series cross-validation** to reduce leakage.
3. **Contract-level data construction** with explicit rollover rules.
4. **Volatility and trend-regime filters** to identify when mean reversion is active.
5. **Long/short asymmetry analysis** for directional differences.
6. **Basis and open-interest variables** to study derivatives-specific information.
7. **Bootstrap confidence intervals** for Sharpe, return, and drawdown.
8. **Deflated Sharpe Ratio or multiple-testing corrections** for optimization bias.
9. **Sensitivity surfaces** rather than reliance on one best parameter set.
10. **Tick and order-book data** for more realistic execution modelling.

---

## Reproducibility

The pipeline uses a fixed Optuna random seed and exports:

```text
VN30_research_outputs/
├── figures/
│   ├── 01_in_sample_equity_comparison.png
│   ├── 02_out_of_sample_equity_comparison.png
│   ├── 03_out_of_sample_drawdown_comparison.png
│   ├── 04_performance_metrics_comparison.png
│   ├── 05_optuna_optimization_history.png
│   ├── 06_optuna_parameter_importance.png
│   └── 07_oos_trade_pnl_distribution.png
├── tables/
│   ├── best_parameters.json
│   ├── data_quality.json
│   ├── performance_comparison.csv
│   ├── optuna_trials.csv
│   ├── equity_baseline_is.csv
│   ├── equity_optimized_is.csv
│   ├── equity_default_oos.csv
│   ├── equity_optimized_oos.csv
│   ├── trades_baseline_is.csv
│   ├── trades_optimized_is.csv
│   ├── trades_default_oos.csv
│   └── trades_optimized_oos.csv
├── research_report.md
└── research_summary.json
```

Optimization results may vary if the dataset, trial count, transaction-cost assumptions, random seed, or search space is changed.

---

## Conclusion

This project provides a structured empirical investigation of mean-reversion trading in the Vietnamese VN30 Futures market.

Parameter optimization produced substantial improvements relative to the default configuration:

- OOS Sharpe increased by 0.53 points.
- OOS win rate increased from 32.71% to 42.50%.
- Maximum drawdown fell from 17.93% to 8.92%.
- Total loss fell from 11.88% to 1.53%.

Nevertheless, the optimized OOS strategy remained marginally unprofitable. The appropriate conclusion is not that optimization discovered a reliable alpha, but that it produced a more selective and risk-controlled strategy whose performance remains sensitive to market regime and parameter stability.

The research demonstrates the importance of separating in-sample optimization from out-of-sample validation and highlights the need for derivatives-specific variables, rollover-aware data construction, and stronger statistical robustness tests when studying the Vietnamese futures market.

---

## Disclaimer

This repository is intended solely for academic research and portfolio demonstration. It does not constitute investment advice, a recommendation to trade, or evidence of future profitability. Futures trading involves leverage and substantial financial risk.
