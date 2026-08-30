"""SQLite access layer.

Thin, dependency-light wrapper around ``sqlite3``. Everything that reads or
writes the local store goes through :class:`Database` so the rest of the system
never hand-rolls SQL or connection handling.

Postgres upgrade path (brief §5): this module is the single seam to swap. Keep
callers using the typed helper methods (``upsert_ohlcv``, ``load_ohlcv``, ...)
rather than ``execute`` directly, and a Postgres-backed implementation can be
dropped in behind the same interface.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from common import config, paths


def now_ms() -> int:
    """Current UTC time in epoch milliseconds (the store's canonical time unit)."""
    return int(time.time() * 1000)


class Database:
    """Owns a single SQLite connection and exposes typed persistence helpers."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.path = Path(db_path) if db_path else config.resolve_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False lets the scheduler's worker thread use this
        # connection. Access is serialized (single-worker executor / WAL), so this
        # is safe -- we never issue truly concurrent writes on one connection.
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.execute("PRAGMA journal_mode = WAL;")
        # WAL permits one writer at a time. The weekly retrain runs as a SEPARATE
        # process writing the same DB, so a tick write can briefly collide with it.
        # Without a busy timeout SQLite raises "database is locked" immediately and
        # the tick drops that bar; wait-and-retry for a few seconds instead.
        self.conn.execute("PRAGMA busy_timeout = 5000;")

    # -- lifecycle ------------------------------------------------------------
    def init_schema(self, schema_path: Path | None = None) -> None:
        """(Re)create tables from schema.sql. Idempotent (all IF NOT EXISTS)."""
        schema_path = schema_path or paths.SCHEMA_SQL
        sql = Path(schema_path).read_text(encoding="utf-8")
        self.conn.executescript(sql)
        self.conn.commit()
        self._migrate()

    def _migrate(self) -> None:
        """Additive migrations for DBs created before newer columns existed.
        SQLite has no ADD COLUMN IF NOT EXISTS, so we check PRAGMA first."""
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(orders)")}
        for col, decl in (("pt_price", "REAL"), ("sl_price", "REAL"),
                          ("max_holding_bars", "INTEGER")):
            if col not in cols:
                self.conn.execute(f"ALTER TABLE orders ADD COLUMN {col} {decl}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- generic escape hatches ----------------------------------------------
    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return list(self.conn.execute(sql, params).fetchall())

    # -- OHLCV ---------------------------------------------------------------
    def upsert_ohlcv(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        rows: Iterable[Sequence[float]],
    ) -> int:
        """Insert OHLCV rows idempotently.

        ``rows`` are ccxt-native ``[ts_ms, open, high, low, close, volume]``.
        INSERT OR REPLACE on the composite PK makes repeated backfills safe.
        Returns the number of rows written.
        """
        payload = [
            (exchange, symbol, timeframe, int(r[0]), float(r[1]), float(r[2]),
             float(r[3]), float(r[4]), float(r[5]))
            for r in rows
        ]
        if not payload:
            return 0
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO ohlcv
                (exchange, symbol, timeframe, ts, open, high, low, close, volume)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.conn.commit()
        self._touch_ingest_state(exchange, symbol, timeframe)
        return len(payload)

    def _touch_ingest_state(self, exchange: str, symbol: str, timeframe: str) -> None:
        row = self.conn.execute(
            "SELECT MIN(ts) AS first_ts, MAX(ts) AS last_ts FROM ohlcv "
            "WHERE exchange=? AND symbol=? AND timeframe=?",
            (exchange, symbol, timeframe),
        ).fetchone()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO ingest_state
                (exchange, symbol, timeframe, first_ts, last_ts, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (exchange, symbol, timeframe, row["first_ts"], row["last_ts"], now_ms()),
        )
        self.conn.commit()

    def get_last_ts(self, exchange: str, symbol: str, timeframe: str) -> int | None:
        """Latest stored bar-open ts for a series, or None if empty."""
        row = self.conn.execute(
            "SELECT last_ts FROM ingest_state WHERE exchange=? AND symbol=? AND timeframe=?",
            (exchange, symbol, timeframe),
        ).fetchone()
        return row["last_ts"] if row and row["last_ts"] is not None else None

    def load_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        exchange: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
        with_funding: bool = False,
    ) -> pd.DataFrame:
        """Load OHLCV as a DataFrame indexed by UTC datetime, sorted ascending.

        ``with_funding`` (opt-in; default off so existing callers/hot paths are
        byte-identical) left-joins a causal ``funding_rate`` column via a backward
        as-of merge, if the ``funding`` table has rows for this symbol.
        """
        clauses = ["symbol=?", "timeframe=?"]
        params: list[Any] = [symbol, timeframe]
        if exchange:
            clauses.append("exchange=?")
            params.append(exchange)
        if start_ts is not None:
            clauses.append("ts>=?")
            params.append(start_ts)
        if end_ts is not None:
            clauses.append("ts<=?")
            params.append(end_ts)
        sql = (
            "SELECT ts, open, high, low, close, volume FROM ohlcv "
            f"WHERE {' AND '.join(clauses)} ORDER BY ts ASC"
        )
        df = pd.read_sql_query(sql, self.conn, params=params)
        if not df.empty:
            if with_funding:
                df = self._merge_funding(symbol, df)
            df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df = df.set_index("dt")
        return df

    def _merge_funding(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        """Backward as-of merge of the funding series onto OHLCV (causal: each bar
        gets the most recent funding settled at or before its open ts). No-op if
        there is no funding for this symbol."""
        f = self._funding_series(symbol)
        if f.empty:
            return df
        return pd.merge_asof(df.sort_values("ts"), f, on="ts", direction="backward")

    def _funding_series(self, symbol: str) -> pd.DataFrame:
        """Ascending (ts, funding_rate) for a symbol; empty frame if none / no table."""
        try:
            return pd.read_sql_query(
                "SELECT ts, funding_rate FROM funding WHERE symbol=? ORDER BY ts ASC",
                self.conn, params=[symbol])
        except Exception:  # noqa: BLE001 - table may not exist on an old DB
            return pd.DataFrame(columns=["ts", "funding_rate"])

    def upsert_funding(self, source: str, symbol: str, rows: Iterable[Sequence[Any]]) -> int:
        """Idempotently store funding rows ``(ts_ms, funding_rate)`` for a symbol."""
        payload = [(source, symbol, int(ts), float(rate))
                   for ts, rate in rows if rate is not None]
        if not payload:
            return 0
        self.conn.executemany(
            "INSERT OR REPLACE INTO funding (source, symbol, ts, funding_rate) "
            "VALUES (?, ?, ?, ?)", payload)
        self.conn.commit()
        return len(payload)

    def load_ohlcv_map(
        self,
        symbols: list[str],
        timeframe: str,
        exchange: str | None = None,
        with_funding: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """Load several symbols at once into a {symbol: DataFrame} mapping."""
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            df = self.load_ohlcv(sym, timeframe, exchange=exchange, with_funding=with_funding)
            if not df.empty:
                out[sym] = df
        return out

    # -- signals -------------------------------------------------------------
    def insert_signals(self, rows: Iterable[Sequence[Any]]) -> int:
        """Insert signal events idempotently.

        Each row is ``(strategy_id, symbol, timeframe, ts, side, strength,
        context_json)`` -- exactly ``SignalEvent.to_row()``. INSERT OR IGNORE on
        the UNIQUE(strategy_id, symbol, timeframe, ts) constraint makes re-runs
        safe. Returns rows actually written.
        """
        payload = [(*r, now_ms()) for r in rows]
        if not payload:
            return 0
        before = self.conn.total_changes
        self.conn.executemany(
            """
            INSERT OR IGNORE INTO signals
                (strategy_id, symbol, timeframe, ts, side, strength, context, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.conn.commit()
        return self.conn.total_changes - before

    def load_signals(self, strategy_id: str | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM signals"
        params: list[Any] = []
        if strategy_id:
            sql += " WHERE strategy_id=?"
            params.append(strategy_id)
        sql += " ORDER BY ts ASC"
        return pd.read_sql_query(sql, self.conn, params=params)

    def clear_signals(self, strategy_id: str | None = None) -> None:
        """Delete stored signals (and cascade labels/features/predictions)."""
        if strategy_id:
            self.execute("DELETE FROM signals WHERE strategy_id=?", (strategy_id,))
        else:
            self.execute("DELETE FROM signals")

    # -- labels / features / predictions (Phase 3) ---------------------------
    def upsert_labels(self, labels: pd.DataFrame) -> int:
        """Store triple-barrier labels. ``labels`` has the triple_barrier columns."""
        if labels.empty:
            return 0
        ts = now_ms()
        payload = [
            (int(r.signal_id), int(r.label), float(r.realized_ret), str(r.barrier_hit),
             int(r.entry_ts), int(r.exit_ts), float(r.pt_price), float(r.sl_price),
             int(r.label_end_ts), ts)
            for r in labels.itertuples(index=False)
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO labels
                (signal_id, label, realized_ret, barrier_hit, entry_ts, exit_ts,
                 pt_price, sl_price, label_end_ts, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.conn.commit()
        return len(payload)

    def upsert_features(self, feature_set_version: str, features_by_id: dict[int, str]) -> int:
        """Store per-signal feature JSON blobs. ``features_by_id`` = {signal_id: json}."""
        if not features_by_id:
            return 0
        ts = now_ms()
        payload = [(int(sid), feature_set_version, js, ts) for sid, js in features_by_id.items()]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO features (signal_id, feature_set_version, features, created_at)
            VALUES (?, ?, ?, ?)
            """,
            payload,
        )
        self.conn.commit()
        return len(payload)

    def upsert_predictions(self, rows: Iterable[Sequence[Any]]) -> int:
        """Store meta-model predictions. Each row: (signal_id, model_id, proba,
        decision, threshold)."""
        payload = [(*r, now_ms()) for r in rows]
        if not payload:
            return 0
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO predictions
                (signal_id, model_id, proba, decision, threshold, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self.conn.commit()
        return len(payload)

    def insert_model_version(
        self,
        strategy_id: str | None,
        version: str,
        train_start_ts: int | None,
        train_end_ts: int | None,
        metrics_json: str,
        feature_importance_json: str,
        artifact_path: str,
    ) -> int:
        """Register a trained model version; returns its row id."""
        cur = self.conn.execute(
            """
            INSERT OR REPLACE INTO model_versions
                (strategy_id, version, trained_at, train_start_ts, train_end_ts,
                 metrics, feature_importance, artifact_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (strategy_id, version, now_ms(), train_start_ts, train_end_ts,
             metrics_json, feature_importance_json, artifact_path),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def latest_model_version(self, strategy_id: str | None) -> sqlite3.Row | None:
        rows = self.query(
            "SELECT * FROM model_versions WHERE strategy_id IS ? ORDER BY trained_at DESC LIMIT 1",
            (strategy_id,),
        )
        return rows[0] if rows else None

    # -- orders (Phase 5, paper by default) ----------------------------------
    def insert_order(
        self, signal_id: int | None, strategy_id: str, symbol: str, side: int,
        mode: str, size_usd: float, entry_ts: int, entry_price: float, meta_proba: float,
        pt_price: float | None = None, sl_price: float | None = None,
        max_holding_bars: int | None = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO orders
                (signal_id, strategy_id, symbol, side, mode, status, size_usd,
                 entry_ts, entry_price, meta_proba, pt_price, sl_price,
                 max_holding_bars, created_at)
            VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (signal_id, strategy_id, symbol, side, mode, size_usd, entry_ts,
             entry_price, meta_proba, pt_price, sl_price, max_holding_bars, now_ms()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def load_open_orders(self, mode: str | None = None) -> list[sqlite3.Row]:
        """Open positions -- used to REBUILD state after a scheduler restart."""
        if mode:
            return self.query("SELECT * FROM orders WHERE status='open' AND mode=?", (mode,))
        return self.query("SELECT * FROM orders WHERE status='open'")

    # -- scheduler control (cross-process) -----------------------------------
    def get_control_state(self) -> str:
        rows = self.query("SELECT state FROM system_control WHERE id=1")
        return rows[0]["state"] if rows else "paused"

    def set_control_state(self, state: str, note: str | None = None) -> None:
        if state not in ("running", "paused", "stopped"):
            raise ValueError(f"invalid control state: {state!r}")
        self.conn.execute(
            """
            INSERT INTO system_control (id, state, note, updated_at) VALUES (1, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET state=excluded.state, note=excluded.note,
                                          updated_at=excluded.updated_at
            """,
            (state, note, now_ms()),
        )
        self.conn.commit()

    def close_order(self, order_id: int, exit_ts: int, exit_price: float, realized_pnl: float) -> None:
        self.conn.execute(
            "UPDATE orders SET status='closed', exit_ts=?, exit_price=?, realized_pnl=? WHERE id=?",
            (exit_ts, exit_price, realized_pnl, order_id),
        )
        self.conn.commit()

    def get_strategy_threshold(self, strategy_id: str) -> float | None:
        """Representative live decision threshold = median of the latest model's
        per-fold OOS thresholds stored in predictions."""
        rows = self.query(
            """
            SELECT p.threshold AS t FROM predictions p
            JOIN model_versions m ON m.id = p.model_id
            WHERE m.strategy_id = ?
              AND m.id = (SELECT MAX(id) FROM model_versions WHERE strategy_id = ?)
            """,
            (strategy_id, strategy_id),
        )
        vals = sorted(r["t"] for r in rows if r["t"] is not None)
        if not vals:
            return None
        return float(vals[len(vals) // 2])

    def load_backtest_frame(self, strategy_id: str | None = None) -> pd.DataFrame:
        """Signals joined with labels + OOS predictions -- the backtest universe.

        Only signals that are BOTH resolvable (have a label) AND were scored
        out-of-sample (have a prediction) are returned, so RAW vs META compare on
        an identical set. Columns: signal_id, strategy_id, symbol, ts, side, label,
        realized_ret, entry_ts, exit_ts, barrier_hit, proba, decision, threshold.
        """
        sql = """
            SELECT s.id AS signal_id, s.strategy_id, s.symbol, s.ts, s.side,
                   l.label, l.realized_ret, l.entry_ts, l.exit_ts, l.barrier_hit,
                   p.proba, p.decision, p.threshold
            FROM signals s
            JOIN labels l      ON l.signal_id = s.id
            JOIN predictions p ON p.signal_id = s.id
        """
        params: list[Any] = []
        if strategy_id:
            sql += " WHERE s.strategy_id = ?"
            params.append(strategy_id)
        sql += " ORDER BY l.entry_ts ASC"
        return pd.read_sql_query(sql, self.conn, params=params)

    def load_labels(self, strategy_id: str | None = None) -> pd.DataFrame:
        if strategy_id:
            return pd.read_sql_query(
                "SELECT l.* FROM labels l JOIN signals s ON s.id=l.signal_id "
                "WHERE s.strategy_id=?", self.conn, params=[strategy_id])
        return pd.read_sql_query("SELECT * FROM labels", self.conn)

    # -- alerts (Phase 6) ----------------------------------------------------
    def insert_alert(self, ts: int, severity: str, source: str, message: str, delivered: int) -> int:
        cur = self.conn.execute(
            "INSERT INTO alerts (ts, severity, source, message, delivered) VALUES (?, ?, ?, ?, ?)",
            (ts, severity, source, message, delivered),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def load_alerts(self, limit: int = 100, min_severity: str | None = None) -> pd.DataFrame:
        order = {"info": 0, "warning": 1, "critical": 2}
        sql = "SELECT * FROM alerts"
        params: list[Any] = []
        if min_severity and min_severity in order:
            allowed = [s for s, v in order.items() if v >= order[min_severity]]
            sql += " WHERE severity IN (%s)" % ",".join("?" * len(allowed))
            params.extend(allowed)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(limit)
        return pd.read_sql_query(sql, self.conn, params=params)

    def series_last_ts(self) -> list[sqlite3.Row]:
        """Per-series (exchange,symbol,timeframe) last stored bar ts for freshness checks."""
        return self.query("SELECT exchange, symbol, timeframe, last_ts FROM ingest_state")

    def ingest_summary(self) -> pd.DataFrame:
        """Coverage table for CLI/dashboard: rows + date range per series."""
        return pd.read_sql_query(
            """
            SELECT s.exchange, s.symbol, s.timeframe,
                   s.first_ts, s.last_ts,
                   (SELECT COUNT(*) FROM ohlcv o
                    WHERE o.exchange=s.exchange AND o.symbol=s.symbol
                      AND o.timeframe=s.timeframe) AS n_bars
            FROM ingest_state s
            ORDER BY s.symbol
            """,
            self.conn,
        )
