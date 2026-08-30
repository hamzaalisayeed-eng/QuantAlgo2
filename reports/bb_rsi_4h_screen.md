# bb_rsi_reversion at 4h — triple-barrier screen (2026-08-09)

Hypothesis: bb_rsi lost at 1h (deployable −3.2% net of 0.30% cost) because 1h
bounces are small vs the fixed cost; **4h bounces are bigger and may clear it.**
Method: resample 1h→4h (open=first/high=max/low=min/close=last/vol=sum) for
**BTC, ETH, SOL, XRP** (DOGE dropped — its 1h edge was a concentration artifact).
Per-signal return via **triple-barrier** (PT=4.0 / SL=2.0 ATR, max_holding=12 bars
= 2 days, ATR14) — the correct exit model for a mean-reversion strategy. Net =
gross − 0.30% cost. In-sample (full history), no meta gate, no walk-forward OOS.

| Param set | Trades | Win% | Avg gross/trade | **Avg NET/trade** | Total net (sum) |
|-----------|-------:|-----:|----------------:|------------------:|----------------:|
| baseline (RSI<25, 2.0σ) | 236 | 45.3% | −0.162% | **−0.462%** | −109% |
| **deeper (RSI<20, 2.5σ)** | 58 | 50.0% | +1.278% | **+0.978%** | **+56.7%** |

Per-symbol (deeper variant): SOL +2.23%, XRP +3.89%, ETH +0.53% net — **BTC −1.53%** (n=16).

## Verdict: PROMISING but not proven — worth a full 4h pipeline
- The **deeper-oversold 4h variant clears the cost hurdle comfortably**: +0.98%
  net/trade vs the 1h version's negative. Deeper oversold (RSI<20 + 2.5σ) selects
  fewer, higher-conviction bounces whose reversion dwarfs the 0.30% cost — exactly
  the "trade less / wider edge" fix cost-viability demands. The **baseline 4h still
  loses** (−0.46%), so it's specifically the deeper threshold that works.
- **Caveats (why "promising", not "adopt"):** the sample is **thin (58 trades,
  11–19/symbol)** and **concentrated** — SOL/XRP carry it, BTC is negative. This
  is an in-sample screen (params chosen seeing the outcome) with no meta gate and
  no purged walk-forward OOS, so the level is optimistic.
- **Recommendation:** this is the one candidate worth promoting to a **full 4h meta
  pipeline** — add a `bb_rsi_reversion_4h` config (or a 4h data path), generate
  signals, train with purged walk-forward CV, and backtest net of cost to see if
  the edge survives OOS + meta. If it holds even at half the screened level it's a
  viable diversifier (mean-reversion, uncorrelated to the trend trio). BTC may be
  worth excluding.
