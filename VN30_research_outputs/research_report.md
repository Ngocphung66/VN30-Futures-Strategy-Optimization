# VN30 Futures Mean-Reversion Research Results

## Research design

- In-sample baseline and optimization: 2023-01-01 to 2024-01-01.
- Final out-of-sample evaluation: 2024-01-01 to 2026-01-01.
- Raw input: five-minute OHLCV.
- Optimization: 100 Optuna trials across 5m, 15m, 30m and 1h.
- Objective: Sharpe ratio minus drawdown penalty plus a small trade-count bonus.
- Execution: signal at bar close, entry at next-bar open, conservative stop-first rule when TP and SL occur in the same bar.

## Default parameters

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

## Optimized parameters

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

## Main results

| Stage | Return | Win rate | Sharpe | Max drawdown | Trades |
|---|---:|---:|---:|---:|---:|
| Baseline IS | -14.51% | 31.73% | -2.276 | -15.23% | 249 |
| Optimized IS | 4.64% | 53.62% | 1.096 | -3.67% | 69 |
| Default OOS benchmark | -11.88% | 32.71% | -0.574 | -17.93% | 483 |
| Optimized OOS | -1.53% | 42.50% | -0.048 | -8.92% | 120 |

## OOS improvement versus default parameters

- Return difference: +10.35%.
- Win-rate difference: +9.79%.
- Sharpe difference: +0.526.
- Relative Sharpe change: +91.68% when the default Sharpe is non-zero.

## Interpretation discipline

An improved in-sample result is not evidence of a profitable strategy. The main conclusion must be based on the optimized OOS row. If OOS performance deteriorates, the correct interpretation is parameter overfitting or regime instability rather than a coding failure. The public DNSE chart endpoint, the rolling VN30F1M alias, transaction-cost uncertainty and intrabar OHLC ambiguity must remain explicit study limitations.
