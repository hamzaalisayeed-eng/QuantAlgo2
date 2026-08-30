# QuantAlgo — A Crypto Meta-Labeling Trading System

> ⚠️ **Experimental & educational project only.** This was built strictly to
> learn and experiment with **meta-labeling**, rule-based trading strategies, and
> the machine-learning workflow around them (feature engineering, leakage-safe
> validation, calibration, drift monitoring). It is **not** financial advice, it
> is **not** a production trading system, and it has **never** traded real money.
> It runs **paper-only by default** and live trading is deliberately hard-gated.
> Any backtested numbers below are in-sample research artifacts on a single
> historical period and should be treated as illustrative, not predictive. Do not
> trade real capital based on this code.

A personal, locally-run system that explores trading crypto using a
**meta-labeling** architecture (in the spirit of Marcos López de Prado's
*Advances in Financial Machine Learning*). Several rule-based *primary*
strategies emit noisy directional signals; a gradient-boosted **meta-model**
then decides, per signal, whether the trade is actually worth taking
(bet / no-bet) and, optionally, how large.

---

## What is meta-labeling, and why is it the point of this project?

Most people try to build one model (or one rule) that predicts *direction* —
"will price go up or down?" That's hard, and direction models tend to be noisy.

**Meta-labeling splits the problem into two:**

1. **Primary model decides *side* (direction).** Here these are simple, rule-based
   strategies — momentum, breakout, cross-sectional ranking, etc. They are
   intentionally *not* ML. Each one emits a stream of directional "signal events"
   (`+1` long / `-1` short). They fire often and are frequently wrong.

2. **Meta-model decides *whether to act*.** A gradient-boosted classifier
   (LightGBM) looks at the *context* around each signal (regime, volatility,
   session, strategy-specific features) and estimates `P(win | this signal)`.
   Above a chosen threshold → take the trade; below → skip it. It never decides
   direction — only bet / no-bet (and optional sizing).

This is powerful for a few reasons the project tries to demonstrate:

- You can keep a **high-recall, low-precision** primary rule and let the
  meta-model do the precision filtering.
- The two halves are **independently debuggable** — "bad strategy" vs. "bad
  meta-model" don't get tangled together.
- It's a natural place to enforce ML discipline that trading data punishes you
  for skipping: **no lookahead features**, **no random splits** (only purged +
  embargoed walk-forward CV), sample-uniqueness weighting for overlapping labels,
  probability calibration, and drift/health monitoring.

Interestingly, the project also documents where meta-labeling *doesn't* help:
pure trend-following strategies get *hurt* by the meta filter (it screens out the
rare huge winners that make trend-following work), so those trade "raw." Learning
*when the technique applies* was part of the exercise.

---

## How it works (end to end)

```
                 ┌─────────────────┐
   OHLCV bars →  │ Primary strategy │  emits directional signal events (side only)
   (ccxt)        └────────┬─────────┘
                          │
                 ┌────────▼─────────┐
                 │   Meta-model      │  P(win | signal context) → bet / no-bet / size
                 │  (LightGBM +      │  (skipped for `use_meta: false` strategies)
                 │   calibration)    │
                 └────────┬─────────┘
                          │
                 ┌────────▼─────────┐
                 │  Risk manager     │  position/exposure caps, daily-drawdown kill-switch
                 └────────┬─────────┘
                          │
                 ┌────────▼─────────┐
                 │  Order manager    │  paper fills (taker/maker model, net of costs)
                 └───────────────────┘
```

Every trade must pass **primary → meta-model → risk manager → order manager.**
Primary strategies never place trades directly.

### The meta-labeling pipeline in detail
- **Triple-barrier labeling** (`meta_labeling/triple_barrier.py`): each signal is
  labeled a win/loss by whichever barrier it hits first — profit-take, stop-loss,
  or a time limit. (This is the *only* place the code intentionally looks ahead,
  and only to build training labels — never to build features.)
- **Sample-uniqueness weights** (`sample_weights.py`): overlapping label windows
  are down-weighted so concurrent, non-independent samples don't dominate.
- **Feature builder** (`feature_builder.py`): global features (`regime_*`,
  `vol_*`, `session_*`) plus per-strategy namespaced features (`momentum_*`,
  `volbreak_*`, …). **No feature may use data at/after a signal's decision
  timestamp** — the #1 bug source, so it's *tested*, not assumed.
- **Purged + embargoed walk-forward CV** (`validation.py`): the only splitting
  allowed. No random train/test splits anywhere. Leakage is verified in
  `tests/test_purged_cv.py` and `tests/test_leakage_audit.py`.
- **Model + calibration** (`model.py`): LightGBM classifier with probability
  calibration so the `P(win)` threshold means what it says.
- **Registry** (`registry.py`): versioned model artifacts.

---

## Project status

The system is built out through all planned phases (foundation → strategies →
meta-labeling core → backtest integration → paper execution → monitoring →
dashboard → hardening). The test suite (~80 tests) covers labeling, leakage,
validation, risk, execution, and injected-failure scenarios.

**Again: this is research/education code.** It reflects one person experimenting;
expect rough edges, opinionated config, and results that are period-specific.

---

## Repository layout

```
config/            system.yaml, meta_model.yaml, strategies/<id>.yaml
common/            config loader (config.py), paths (paths.py)
data/ingestion/    ccxt exchange connector (exchange_source.py)
data/storage/      schema.sql + SQLite access layer (db.py)
strategies/        BaseStrategy + one module per primary strategy
meta_labeling/     triple_barrier, feature_builder, validation, model, registry
backtesting/       engine, portfolio combiner, metrics
execution/         signal_router, order_manager, risk_manager, exchange_client (live hard-gated)
monitoring/        health_checks, alerting (Discord), logger
backend/api/       FastAPI serving the dashboard
frontend/          dark-themed, no-build single-page trading terminal
scripts/           init_db, backfill, backtest, train_meta_model, run_live, run_dashboard, …
tests/             leakage tests are first-class here
docs/              DEPLOYMENT.md, STRATEGY_RESEARCH.md
```

---

## Strategies included

Rule-based primary strategies (each emits side-only signals; the meta-model or a
raw pass decides whether to act):

- `cross_asset_momentum` — cross-asset momentum (meta-gated).
- `cross_sectional_rs` — rank a basket, hold the strongest names (meta-gated).
- `donchian_breakout` — channel breakout, traded **raw** (meta-labeling hurts
  trend-following).
- Plus several disabled/experimental strategies kept for research
  (`mean_reversion_stat_arb`, `volatility_breakout`, `dip_buyer`,
  `bb_rsi_reversion`, `funding_carry`, `intraday_tsm`, `session_seasonality`,
  `squeeze_breakout`).

Each strategy carries a `use_meta` flag so the router and backtest know whether to
apply the meta filter. See `docs/STRATEGY_RESEARCH.md` for the reasoning and
`docs/DEPLOYMENT.md` for the (paper) deployment notes.

> The backtest numbers in `docs/` and `CLAUDE.md` are in-sample research on a
> single ~4.5-year window. They are useful for comparing *relative* structure
> between strategies; the absolute levels almost certainly overstate what a live
> system would achieve. Treat them accordingly.

---

## Design guardrails (the "golden rules")

These are enforced and tested because financial ML is unusually easy to fool
yourself with:

- **No random train/test splits** — only purged + embargoed walk-forward CV.
- **No lookahead features** — never use data at/after a signal's decision time.
- **Primary strategies never trade directly** — always via the meta layer.
- **Paper trading only by default** — live mode is gated behind an explicit,
  separate confirmation and never wires real orders silently.
- **No secrets in code/YAML** — only in a gitignored `.env`, read via
  `common.config.get_secret`.
- **Strategy vs. meta-core kept cleanly separated** so failures are debuggable.

---

## Setup & running

Requires Python 3.11+ (developed on 3.14).

```bash
# 1. Install
pip install -e .            # editable install (or: pip install -r requirements.txt)

# 2. (optional) configure secrets — none are needed for public OHLCV backfill
cp .env.example .env        # then fill in values if you want Discord alerts, etc.

# 3. Initialize local storage and pull data
python scripts/init_db.py   # create the local SQLite store
python scripts/backfill.py  # backfill OHLCV for the configured universe

# 4. Run the test suite
pytest

# 5. Explore
python scripts/backtest_pipeline.py   # RAW vs META backtest -> reports/
python scripts/train_meta_model.py    # train + calibrate the meta-model
python scripts/run_dashboard.py       # FastAPI + terminal dashboard
python scripts/run_live.py --simulate # replay signals through the paper engine
```

### Configuration
- `config/system.yaml` — exchange, universe, timeframe, storage, risk, execution,
  costs, portfolio combiner, monitoring.
- `config/meta_model.yaml` — labeling barriers, model, validation, decision
  threshold, retraining.
- `config/strategies/*.yaml` — one file per primary strategy (auto-discovered).
- Secrets go in a gitignored `.env` (copy `.env.example`). **Public OHLCV needs no
  API key.** Exchange keys are only ever needed for private endpoints (which stay
  paper-gated by default).

### Data source
Uses `ccxt` as an abstraction layer; default exchange is **binanceus** (US-legal
and supports deep `since`-paginated history for backfill). Swap the venue/universe
in `config/system.yaml` — ingestion and the dashboard are data-driven off it.

---

## Tech

Python · LightGBM · pandas/numpy · ccxt · SQLite · FastAPI · vanilla-JS dashboard
· pytest.

---

## Disclaimer

This project is provided for **educational and experimental purposes only**. It
is not investment advice. Nothing here is a recommendation to buy, sell, or hold
any asset. Cryptocurrency trading carries substantial risk of loss. The author(s)
accept no liability for any use of this code. If you run it against a live
exchange (which is intentionally difficult), you do so entirely at your own risk.
