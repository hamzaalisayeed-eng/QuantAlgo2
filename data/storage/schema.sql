-- =============================================================================
-- QuantAlgo local storage schema (SQLite).
--
-- Goal (brief §5): persist everything needed to reconstruct "what did the system
-- know and decide, and when" -- raw OHLCV, computed features, signal events,
-- meta-model predictions, orders/trades, and model version metadata; all
-- timestamped and versioned.
--
-- Timestamps are stored as INTEGER epoch MILLISECONDS (UTC). This matches ccxt's
-- native OHLCV format and sidesteps timezone/text-parsing ambiguity.
--
-- Postgres upgrade path: types map cleanly (INTEGER->BIGINT, REAL->DOUBLE
-- PRECISION, TEXT->TEXT/JSONB). The JSON-in-TEXT columns (feature vectors,
-- context blobs) would become JSONB. Nothing here uses SQLite-only features.
-- =============================================================================

PRAGMA journal_mode = WAL;      -- better concurrent read/write for a live loop
PRAGMA foreign_keys = ON;

-- --- Raw market data ---------------------------------------------------------
-- One row per (exchange, symbol, timeframe, bar-open-time). Idempotent backfill
-- relies on the UNIQUE constraint + INSERT OR REPLACE.
CREATE TABLE IF NOT EXISTS ohlcv (
    exchange   TEXT    NOT NULL,
    symbol     TEXT    NOT NULL,          -- ccxt unified symbol, e.g. "BTC/USDT"
    timeframe  TEXT    NOT NULL,          -- e.g. "1h"
    ts         INTEGER NOT NULL,          -- bar open time, epoch ms UTC
    open       REAL    NOT NULL,
    high       REAL    NOT NULL,
    low        REAL    NOT NULL,
    close      REAL    NOT NULL,
    volume     REAL    NOT NULL,
    PRIMARY KEY (exchange, symbol, timeframe, ts)
);
CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_tf_ts ON ohlcv (symbol, timeframe, ts);

-- --- Bookkeeping: track backfill coverage per series -------------------------
CREATE TABLE IF NOT EXISTS ingest_state (
    exchange     TEXT    NOT NULL,
    symbol       TEXT    NOT NULL,
    timeframe    TEXT    NOT NULL,
    first_ts     INTEGER,                 -- earliest bar stored
    last_ts      INTEGER,                 -- latest bar stored
    updated_at   INTEGER NOT NULL,        -- when this row was last touched, ms
    PRIMARY KEY (exchange, symbol, timeframe)
);

-- --- Perpetual funding rates (external non-price signal) ---------------------
-- Spot venues (binanceus) have no funding; we pull perp funding from a futures
-- venue (e.g. OKX) as a market-wide SENTIMENT/CARRY signal for spot-long timing.
-- `symbol` is normalized to the base/quote spot symbol ("BTC/USDT") so it joins
-- onto OHLCV; `source` records the venue the funding came from. `ts` is the
-- funding-settlement time (typically every 8h), epoch ms UTC.
CREATE TABLE IF NOT EXISTS funding (
    source        TEXT    NOT NULL,         -- funding venue, e.g. "okx"
    symbol        TEXT    NOT NULL,          -- normalized "BTC/USDT"
    ts            INTEGER NOT NULL,          -- funding settlement time, epoch ms UTC
    funding_rate  REAL    NOT NULL,          -- period funding rate (fraction)
    PRIMARY KEY (source, symbol, ts)
);
CREATE INDEX IF NOT EXISTS idx_funding_symbol_ts ON funding (symbol, ts);

-- --- Signal events emitted by primary strategies (Phase 2) -------------------
-- The primary strategy NEVER trades directly; it records an event here that the
-- meta-labeling layer later scores. `context` is a JSON blob of the
-- strategy-specific meta-labeling inputs described in brief §2.
CREATE TABLE IF NOT EXISTS signals (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id  TEXT    NOT NULL,
    symbol       TEXT    NOT NULL,
    timeframe    TEXT    NOT NULL,
    ts           INTEGER NOT NULL,        -- decision timestamp, epoch ms UTC
    side         INTEGER NOT NULL,        -- +1 long, -1 short (0 = none, not stored)
    strength     REAL,                    -- raw strategy score/strength
    context      TEXT,                    -- JSON: strategy-specific context
    created_at   INTEGER NOT NULL,
    UNIQUE (strategy_id, symbol, timeframe, ts)
);
CREATE INDEX IF NOT EXISTS idx_signals_strat_ts ON signals (strategy_id, ts);

-- --- Triple-barrier labels for signals (Phase 3) -----------------------------
CREATE TABLE IF NOT EXISTS labels (
    signal_id      INTEGER PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
    label          INTEGER,               -- 1 win (hit PT first), 0 otherwise
    realized_ret   REAL,                  -- realized return of the barrier outcome
    barrier_hit    TEXT,                  -- 'pt' | 'sl' | 'vertical'
    entry_ts       INTEGER,
    exit_ts        INTEGER,
    pt_price       REAL,
    sl_price       REAL,
    label_end_ts   INTEGER,               -- end of label window (for purge/embargo)
    created_at     INTEGER NOT NULL
);

-- --- Assembled feature vectors per signal (Phase 3) --------------------------
-- Stored as a JSON map so the schema doesn't churn as features evolve; the
-- feature_set_version pins which builder produced them (leakage audits, drift).
CREATE TABLE IF NOT EXISTS features (
    signal_id            INTEGER PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
    feature_set_version  TEXT    NOT NULL,
    features             TEXT    NOT NULL,   -- JSON: {feature_name: value}
    created_at           INTEGER NOT NULL
);

-- --- Meta-model registry (Phase 3) -------------------------------------------
CREATE TABLE IF NOT EXISTS model_versions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy_id        TEXT,                -- NULL for a unified cross-strategy model
    version            TEXT    NOT NULL,    -- semantic/version tag
    trained_at         INTEGER NOT NULL,
    train_start_ts     INTEGER,
    train_end_ts       INTEGER,
    metrics            TEXT,                -- JSON: precision/recall/f1/pnl, etc.
    feature_importance TEXT,               -- JSON: feature -> importance/SHAP
    artifact_path      TEXT,               -- serialized model on disk (gitignored)
    UNIQUE (strategy_id, version)
);

-- --- Meta-model predictions at decision time (Phase 3/5) ---------------------
CREATE TABLE IF NOT EXISTS predictions (
    signal_id     INTEGER PRIMARY KEY REFERENCES signals(id) ON DELETE CASCADE,
    model_id      INTEGER REFERENCES model_versions(id),
    proba         REAL    NOT NULL,        -- calibrated P(win | context)
    decision      INTEGER NOT NULL,        -- 1 take, 0 skip
    threshold     REAL    NOT NULL,        -- threshold used for this decision
    created_at    INTEGER NOT NULL
);

-- --- Orders / trades (Phase 5; paper by default) -----------------------------
CREATE TABLE IF NOT EXISTS orders (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id      INTEGER REFERENCES signals(id),
    strategy_id    TEXT    NOT NULL,
    symbol         TEXT    NOT NULL,
    side           INTEGER NOT NULL,       -- +1 long, -1 short
    mode           TEXT    NOT NULL,       -- 'paper' | 'live'
    status         TEXT    NOT NULL,       -- 'open' | 'closed' | 'rejected' | 'error'
    size_usd       REAL,
    entry_ts       INTEGER,
    entry_price    REAL,
    exit_ts        INTEGER,
    exit_price     REAL,
    realized_pnl   REAL,
    meta_proba     REAL,                   -- meta-model proba at entry (for trade log)
    pt_price       REAL,                   -- barrier prices + horizon, so an open
    sl_price       REAL,                   -- position can be RECOVERED after a
    max_holding_bars INTEGER,              -- scheduler restart (see order_manager)
    created_at     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_strategy ON orders (strategy_id, entry_ts);

-- --- Alerts / events log (Phase 6) -------------------------------------------
CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          INTEGER NOT NULL,
    severity    TEXT    NOT NULL,          -- 'info' | 'warning' | 'critical'
    source      TEXT    NOT NULL,          -- e.g. 'data', 'meta_model', 'risk'
    message     TEXT    NOT NULL,
    delivered   INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts (ts);

-- --- Scheduler control (cross-process pause/resume/stop signal) ---------------
-- Single row (id=1). The scheduler polls `state`; the dashboard/CLI set it.
--   running -> trade normally | paused -> stay alive but do not trade
--   stopped -> scheduler shuts the process down gracefully
CREATE TABLE IF NOT EXISTS system_control (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    state       TEXT    NOT NULL DEFAULT 'paused',
    note        TEXT,
    updated_at  INTEGER NOT NULL
);
