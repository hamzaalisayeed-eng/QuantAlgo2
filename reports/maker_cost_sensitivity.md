# Maker-cost sensitivity — return vs round-trip cost (2026-08-09)

Question: **if execution cost drops from 0.30% (taker) toward ~0.10% (maker/limit),
which strategies cross from negative into positive?** Deployable column = META
where `use_meta`, else RAW. Backtest = `backtesting.engine.compare(..., long_only=True)`
over each strategy's OOS-scored signal frame in the DB. Returns are total return
over the OOS period.

| Strategy | use | 0bp | 5bp | 10bp | 15bp | 20bp | 30bp | break-even |
|----------|:---:|----:|----:|-----:|-----:|-----:|-----:|-----------|
| cross_asset_momentum | M | +21.9% | +20.1% | +18.3% | +16.5% | +14.8% | **+11.4%** | >30bp |
| cross_sectional_rs | M | +42.0% | +41.1% | +40.2% | +39.3% | +38.5% | **+36.7%** | >30bp |
| donchian_breakout | R | +151.2% | +135.7% | +121.2% | +107.6% | +94.8% | **+71.7%** | >30bp |
| bb_rsi_reversion | M | +6.8% | +5.0% | **+3.3%** | +1.6% | −0.0% | −3.2% | ~20bp |
| intraday_tsm | M | +22.5% | +11.1% | **+0.9%** | −8.4% | −16.7% | −31.2% | ~10–11bp |
| squeeze_breakout | R | +17.1% | +1.3% | −12.3% | −23.9% | −34.0% | −50.1% | ~5–6bp |
| session_seasonality | M | +37.2% | −2.3% | −30.3% | −50.3% | −64.6% | −82.0% | ~4–5bp |

**Maker-unlock set (negative at 30bp taker, POSITIVE at 10bp maker): `bb_rsi_reversion` (+3.3%), `intraday_tsm` (+0.9%).**

## Verdict
- The **deployed trio is cost-robust** — positive across the entire grid; even at
  30bp the worst is momentum at +11.4%. Cost is not their binding constraint.
- **Cutting to ~10bp maker cost resurrects two of the four candidates**, but only
  modestly: bb_rsi to +3.3% and intraday_tsm to roughly break-even (+0.9%). This
  confirms cost — not signal quality — is what kills those two.
- **`session_seasonality` and `squeeze_breakout` are not cost problems you can
  fix with maker orders** — they break even below ~5bp, i.e. they need essentially
  zero cost/rebates, which real maker execution (fee + adverse selection) won't
  deliver. Note session's striking **+37.2% at 0bp**: there is a real gross
  time-of-day edge, but it is entirely turnover/cost fodder.
- **Implication:** a maker/limit execution layer (~10bp) is worth building — it's
  a live-trading prerequisite anyway, and it would move bb_rsi + intraday_tsm from
  "disabled loser" to "marginal keeper." It does *not* rescue the two highest-
  frequency ideas.
