# CLAUDE.md — QuantAlgo project conventions & architecture

Personal, locally-run crypto **meta-labeling** trading system. The meta-labeling
model is the star of the show — everything else (data, strategies, execution,
dashboard) exists to feed it and make its quality visible. When trading off
effort, favor the meta-labeling pipeline (features, labeling correctness,
validation rigor, calibration, drift) over polishing any single primary strategy.

## Core architecture (two-model split)
1. **Primary strategies** (rule-based, NOT ML) emit noisy directional *signal
   events* — they decide **side** only and never place trades.
2. **Meta-model** (gradient-boosted classifier) scores each signal:
   `P(win | signal context)` → bet / no-bet (and optional sizing). It decides
   **whether to act**, never direction.

Every trade must pass primary → meta-model → risk manager → order manager.

## Golden rules (from the brief §12 — do not violate)
- **No random train/test splits anywhere** in meta-labeling. Only purged +
  embargoed walk-forward CV. This logic will live in `meta_labeling/validation.py`
  and must be tested for leakage (`tests/test_purged_cv.py`).
- **No lookahead features.** Never use data at/after a signal's decision ts.
  This is the #1 bug source — it must be tested, not assumed.
- **Primary strategies never trade directly** — always via the meta layer.
- **Paper trading only by default.** Live (`execution.mode: live`) is gated and
  requires a separate explicit confirmation; never wire real orders silently.
- **No secrets in code/YAML.** Only in gitignored `.env`, read via
  `common.config.get_secret`.
- **Keep strategies and meta-core cleanly separated** so "bad strategy" vs.
  "bad meta-model" can be debugged independently.

## Layout
```
config/            system.yaml, meta_model.yaml, strategies/<id>.yaml
common/            config loader (config.py), paths (paths.py)
data/ingestion/    ccxt exchange connector (exchange_source.py)
data/storage/      schema.sql + SQLite access layer (db.py)
strategies/        BaseStrategy + one module per primary strategy   [Phase 2]
meta_labeling/     triple_barrier, feature_builder, validation, model, registry [Phase 3]
execution/         signal_router, order_manager, risk_manager, exchange_client [Phase 5]
monitoring/        health_checks, alerting (Discord), logger            [Phase 6]
backend/api/       FastAPI serving the dashboard                        [Phase 7]
frontend/          dark-themed trading terminal dashboard               [Phase 7]
scripts/           init_db.py, backfill.py, backtest.py, train_meta_model.py, run_live.py
tests/             leakage tests are first-class here
```

## Long-only (`execution.long_only: true`)
Default ON. Spot crypto (binanceus) can't short without margin/futures, so short
(`side=-1`) signals are dropped before scoring/trading AND excluded from every
backtest/dashboard number so they reflect what's tradeable. Enforced in one place
each: live = `signal_router._evaluate`; backtest = `run_backtest(long_only=...)`
(threaded through `compare`, `portfolio`, `service`, `backtest_pipeline`); flag =
`common.config.long_only()`. Long-only is a net IMPROVEMENT here (removes a losing
short leg): risk-parity Sharpe 1.20→1.30, operating maxDD −41%→−24%. No retrain
needed — the meta-model scores each long signal identically; shorts are just never
acted on.

## Current strategy roster (long-only, net ~0.30% round-trip cost)
Enabled, each traded the way that survives cost:
- `cross_asset_momentum` — **meta** (`use_meta: true`). Long-only +11.4%/Sh 0.43.
- `cross_sectional_rs` — **meta**. Rank basket, long the strongest names, weekly;
  time-dominant barriers (edge is slow drift). Long-only +36.7%/Sh 0.82.
- `donchian_breakout` — **RAW** (`use_meta: false`). 10-day channel breakout.
  Long-only +71.7%/Sh 0.73/DD −21.8% (BETTER than its L/S +56.3%/0.48/−34%: its
  short trades summed to −400% net and were the whole drag). Meta-labeling HURTS
  trend-following (filters the rare big winners), so it trades raw.
Disabled (lose/don't earn a slot net of cost): `mean_reversion_stat_arb`,
`volatility_breakout`, `dip_buyer` (long-only mean-reversion; tested 2026-07-30 —
only marginally positive standalone Sh 0.13, meta can't help it AUC 0.49, and it
LOWERS the risk-parity blend 1.30→~1.10 because inverse-vol over-weights its
low-vol near-zero-Sharpe stream; kept as `enabled: false` for revisiting).
Deployable long-only portfolios: operating (per-strategy meta/raw) +91.7%/Sh 0.77/
DD −24%; causal risk-parity blend +49%/Sh 1.30/DD −7.3% (weights momentum 54% /
RS 22% / donchian 23%). Roster is trend-heavy (momentum↔donchian corr +0.25); RS
is the uncorrelated anchor. Same Q1 caveats apply (regime, config-level overfit,
thin samples) — trust the relative structure, haircut the levels.

**`use_meta` per-strategy flag:** meta-labeling helps mean-reverting/rotational
edges, hurts pure trend. Each strategy config sets `use_meta`; the signal_router
and backtest respect it (raw = take every risk-approved signal, no meta gate).
Operating portfolio (deployable, per-strategy meta/raw): ~CAGR +17%, Sharpe 0.62
net of costs over OOS — but max DD −41% (needs sizing/vol-targeting before live).
See `docs/DEPLOYMENT.md`.

## Conventions
- **Time** is epoch **milliseconds UTC** everywhere at the storage boundary
  (matches ccxt). Convert to tz-aware datetimes only for display/DataFrames.
- **Symbols**: base assets ("BTC") in configs; ccxt unified symbols ("BTC/USDT")
  at the exchange/storage boundary via `ExchangeSource.to_symbol`.
- **Config over code**: all tunables in YAML; no magic numbers in modules.
- **Signal side**: `+1` long, `-1` short; `0`/no-signal is simply not emitted.
- All persistence goes through `data.storage.db.Database` (the one seam to swap
  SQLite → Postgres later).

## Data source
ccxt abstraction, default exchange `binanceus` (US-legal + deep `since`-paginated
history). Kraken is US-friendly but caps at ~720 recent candles — unsuitable for
backfill. Change venue/universe in `config/system.yaml` (`data.*`); ingestion and
the dashboard are data-driven off it. Public OHLCV needs no API key.

## Adding a new primary strategy (the extension pattern)
The system is designed so a new strategy is additive — no edits elsewhere:
1. **Module**: create `strategies/<id>.py` subclassing `BaseStrategy`
   (Phase 2). Implement signal generation; emit `SignalEvent`s (never trade).
2. **Config**: add `config/strategies/<id>.yaml` with `id`, `enabled`, `symbols`,
   `timeframe`, `params`, and optional `labeling` barrier overrides. It is
   auto-discovered by `config.load_all_strategy_configs()`.
3. **Feature namespace**: put strategy-specific meta-features under a unique
   prefix (`volbreak_*`, `momentum_*`, `meanrev_*`, `<id>_*`) in the shared
   `feature_builder`. Shared/global features (`regime_*`, `vol_*`, `session_*`)
   are reused as-is. Do not rename existing namespaces.
4. **Backtest**: `scripts/backtest.py` picks it up from the registry.
5. **Meta-model**: retrain (`scripts/train_meta_model.py`) — `per_strategy` mode
   trains a model for the new id; `unified` mode adds `strategy_id` as a feature.
6. **Dashboard**: per-strategy views iterate the registry, so the new strategy
   appears automatically once it has signals.

## Setup / run
```
pip install -e .            # or: pip install -r requirements.txt
python scripts/init_db.py   # create SQLite tables
python scripts/backfill.py  # backfill the configured universe
pytest                      # run tests
```

## Build phases (check in after each — see brief §11)
1. ✅ Foundation: scaffolding, config, ingestion, storage schema.
2. ✅ Primary strategies (all three) + naive backtest. Signals persist to `signals`.
3. ✅ Meta-labeling core: triple-barrier, sample-uniqueness weights, feature
   builder, purged/embargoed CV (+ leakage tests), LightGBM + calibration,
   model registry. `scripts/train_meta_model.py` runs the full pipeline.
4. ✅ Backtest integration: `backtesting/` engine (portfolio, non-overlap,
   equity curves) + `scripts/backtest_pipeline.py` RAW vs META. Writes
   `reports/backtest_summary.json`.
5. ✅ Execution engine (paper): `execution/` risk_manager, order_manager,
   exchange_client (live HARD-GATED), signal_router. `scripts/run_live.py`
   --simulate (replay) / live paper poll loop.
6. ✅ Monitoring & alerting: `monitoring/` logger, alerting (Discord webhook,
   severity gating, dedupe, DB-persist), health_checks (stale data, missed bars,
   pred-confidence collapse, feature-NaN, model staleness, daily drawdown).
   `scripts/health_check.py`; wired into router `alert()`.
7. ✅ Frontend dashboard: FastAPI `backend/api` (service.py + app.py) + served
   no-build single-page terminal (`frontend/`, dark, inline-SVG charts).
   Views: Overview, Strategies, Meta-Model, Trades, System. Data-driven off the
   registry so new strategies appear automatically. `scripts/run_dashboard.py`.
8. ✅ Polish: leakage audit (positive+negative controls prove the truncation
   method has power; code scan confirms only triple_barrier looks ahead, for
   labels only), injected-failure verification (stale feed, prediction collapse,
   kill-switch -> critical alert). 80 tests pass.
```
