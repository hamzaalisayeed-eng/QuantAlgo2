"""Data assembly for the dashboard API (Phase 7).

Pure functions: take a Database, return JSON-serializable dicts. All the "is the
meta layer adding value" logic reuses the ONE backtest engine (backtesting/),
so the dashboard and the CLI agree by construction.

Heavy computations (portfolio backtests over tens of thousands of rows) are
memoized with a short TTL so page loads stay snappy without going stale.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from backtesting.engine import compare
from backtesting.portfolio import risk_parity_portfolio
from common import config
from data.ingestion.exchange_source import timeframe_ms
from data.storage.db import Database
from strategies.registry import build_enabled_strategies

_CACHE: dict[str, tuple[float, Any]] = {}


def _cached(key: str, ttl: float, fn: Callable[[], Any]) -> Any:
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    val = fn()
    _CACHE[key] = (now, val)
    return val


def _clean(x: Any) -> Any:
    """Make values JSON-safe (NaN/Inf -> None)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, (np.floating,)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _equity_points(equity: pd.Series, freq: str = "1W") -> list[list]:
    s = equity.resample(freq).last().ffill()
    return [[ts.strftime("%Y-%m-%d"), round(float(v), 2)] for ts, v in s.items()]


def _metrics_clean(m: dict) -> dict:
    return {k: _clean(v) for k, v in m.items()}


def _enabled_ids() -> list[str]:
    return [s.strategy_id for s in build_enabled_strategies()]


# -- overview ----------------------------------------------------------------
def get_overview(db: Database) -> dict:
    sys_cfg = config.load_system_config()
    start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
    cost = config.round_trip_cost_frac()
    lo = config.long_only()

    def _build() -> dict:
        # Operating portfolio: meta where use_meta, else take-all (RAW). This is
        # the deployable configuration, not "meta forced on every strategy".
        frames = []
        for strat in build_enabled_strategies():
            f = db.load_backtest_frame(strat.strategy_id)
            if f.empty:
                continue
            if not bool(strat.config.get("use_meta", True)):
                f = f.copy(); f["decision"] = 1
            frames.append(f)
        if not frames:
            return {"has_data": False}
        allf = pd.concat(frames, ignore_index=True)
        res = compare(allf, starting_equity=start_eq, cost_roundtrip=cost, long_only=lo)
        raw, meta = res["raw"], res["meta"]
        # Hero = the deployable causal risk-parity portfolio (blends the strategies).
        rp = risk_parity_portfolio(db, build_enabled_strategies(), start_eq, cost, long_only=lo)
        rp_block = None
        if rp.get("has_data"):
            m = dict(rp["metrics"]); m["n_trades"] = meta.metrics.get("n_trades")
            rp_block = {"metrics": _metrics_clean(m),
                        "equity": _equity_points(rp["equity"]),
                        "weights": rp["weights"],
                        "method": rp.get("method")}
        return {
            "has_data": True,
            "starting_equity": start_eq,
            # raw = take every signal; meta = per-strategy operating (meta/raw).
            "raw": {"metrics": _metrics_clean(raw.metrics), "equity": _equity_points(raw.equity)},
            "meta": {"metrics": _metrics_clean(meta.metrics), "equity": _equity_points(meta.equity)},
            "risk_parity": rp_block,
            "n_universe": res["n_universe"],
            "cost_roundtrip": cost,
            "long_only": lo,
        }

    data = _cached("overview", 60, _build)
    data["health"] = get_health(db)["summary"]
    data["open_positions"] = _open_positions(db)
    data["live_paper"] = get_live_paper(db)   # actual paper-trading equity (not backtest)
    return data


def _open_positions(db: Database) -> list[dict]:
    rows = db.query(
        "SELECT id, strategy_id, symbol, side, size_usd, entry_ts, entry_price, meta_proba "
        "FROM orders WHERE status='open' ORDER BY entry_ts DESC")
    return [{k: _clean(r[k]) for k in r.keys()} for r in rows]


# -- live paper trading (realized equity from actual paper orders) ------------
def get_live_paper(db: Database) -> dict:
    """Live paper-trading state: realized equity curve + open positions.

    This is the ACTUAL scheduler-driven paper account (mode='paper'), distinct
    from the backtest OOS shown in the hero. Equity is realized-only (compounding
    of closed-trade P&L onto starting equity), matching OrderManager.equity."""
    sys_cfg = config.load_system_config()
    start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))

    closed = db.query(
        "SELECT exit_ts, realized_pnl FROM orders WHERE status='closed' AND mode='paper' "
        "AND exit_ts IS NOT NULL AND realized_pnl IS NOT NULL ORDER BY exit_ts ASC")
    open_rows = db.query(
        "SELECT id, strategy_id, symbol, side, size_usd, entry_ts, entry_price, meta_proba "
        "FROM orders WHERE status='open' AND mode='paper' ORDER BY entry_ts DESC")

    realized = float(sum((r["realized_pnl"] or 0.0) for r in closed))
    equity_pts: list[list] = []
    if closed:
        s = pd.Series([(r["realized_pnl"] or 0.0) for r in closed],
                      index=pd.to_datetime([r["exit_ts"] for r in closed], unit="ms", utc=True))
        cum = start_eq + s.cumsum()
        # Seed the curve at the starting equity so the line begins at the baseline.
        cum = pd.concat([pd.Series([start_eq], index=[cum.index[0]]), cum])
        equity_pts = _equity_points(cum, freq="1D")

    return {
        "has_data": bool(closed) or bool(open_rows),
        "starting_equity": start_eq,
        "current_equity": _clean(start_eq + realized),
        "realized_pnl": _clean(realized),
        "return_pct": _clean(realized / start_eq if start_eq else None),
        "n_closed": len(closed),
        "n_open": len(open_rows),
        "open_positions": [{k: _clean(r[k]) for k in r.keys()} for r in open_rows],
        "equity": equity_pts,
    }


# -- strategies --------------------------------------------------------------
def get_strategies(db: Database) -> dict:
    sys_cfg = config.load_system_config()
    start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
    cost = config.round_trip_cost_frac()

    lo = config.long_only()

    def _build() -> list[dict]:
        out = []
        for sid in _enabled_ids():
            n_signals = db.query("SELECT COUNT(*) c FROM signals WHERE strategy_id=?", (sid,))[0]["c"]
            frame = db.load_backtest_frame(sid)
            if frame.empty:
                out.append({"id": sid, "n_signals": n_signals, "has_model": False})
                continue
            if lo:
                frame = frame[frame["side"] == 1]
            n_scored = len(frame)
            n_taken = int((frame["decision"] == 1).sum())
            res = compare(frame, starting_equity=start_eq, cost_roundtrip=cost, long_only=lo)
            out.append({
                "id": sid, "n_signals": n_signals, "has_model": True,
                "n_scored": n_scored, "n_taken": n_taken, "n_skipped": n_scored - n_taken,
                "raw": {"metrics": _metrics_clean(res["raw"].metrics)},
                "meta": {"metrics": _metrics_clean(res["meta"].metrics)},
            })
        return out

    return {"strategies": _cached("strategies", 60, _build)}


def get_strategy_detail(db: Database, sid: str) -> dict:
    sys_cfg = config.load_system_config()
    start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
    frame = db.load_backtest_frame(sid)
    if frame.empty:
        return {"id": sid, "has_data": False}
    res = compare(frame, starting_equity=start_eq, cost_roundtrip=config.round_trip_cost_frac(),
                  long_only=config.long_only())
    return {
        "id": sid, "has_data": True, "n_universe": res["n_universe"],
        "raw": {"metrics": _metrics_clean(res["raw"].metrics), "equity": _equity_points(res["raw"].equity)},
        "meta": {"metrics": _metrics_clean(res["meta"].metrics), "equity": _equity_points(res["meta"].equity)},
    }


# -- meta-model diagnostics --------------------------------------------------
def get_meta_diagnostics(db: Database, sid: str) -> dict:
    frame = db.load_backtest_frame(sid)
    out: dict = {"id": sid, "has_data": not frame.empty}
    if frame.empty:
        return out

    # Calibration: predicted proba vs realized win-rate, by decile.
    df = frame.dropna(subset=["proba", "label"]).copy()
    df["bin"] = (df["proba"] * 10).clip(0, 9).astype(int)
    calib = []
    for b, g in df.groupby("bin"):
        calib.append({"pred": _clean(g["proba"].mean()),
                      "actual": _clean(g["label"].mean()), "n": int(len(g))})
    out["calibration"] = calib

    # Precision/recall over time (by month of entry).
    df["month"] = pd.to_datetime(df["entry_ts"], unit="ms", utc=True).dt.strftime("%Y-%m")
    pr = []
    for m, g in df.groupby("month"):
        taken = g["decision"] == 1
        tp = int(((g["label"] == 1) & taken).sum())
        fp = int(((g["label"] == 0) & taken).sum())
        fn = int(((g["label"] == 1) & ~taken).sum())
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        pr.append({"month": m, "precision": _clean(prec), "recall": _clean(rec), "n": int(len(g))})
    out["precision_recall"] = pr

    # Feature importance (gain + SHAP) from the latest registered model.
    row = db.latest_model_version(sid)
    out["model"] = None
    if row is not None:
        imp = json.loads(row["feature_importance"] or "{}")
        gain = imp.get("gain", {})
        shap = imp.get("shap_mean_abs", {})
        top = sorted(gain.items(), key=lambda kv: kv[1], reverse=True)[:15]
        out["feature_importance"] = [
            {"feature": k, "gain": _clean(v), "shap": _clean(shap.get(k))} for k, v in top]
        metrics = json.loads(row["metrics"] or "{}")
        out["model"] = {"version": row["version"], "trained_at": row["trained_at"],
                        "metrics": {k: _clean(v) for k, v in metrics.items()}}

    # Version history.
    hist = db.query(
        "SELECT version, trained_at, metrics FROM model_versions WHERE strategy_id=? "
        "ORDER BY trained_at DESC LIMIT 10", (sid,))
    out["history"] = [{"version": r["version"], "trained_at": r["trained_at"],
                       "metrics": {k: _clean(v) for k, v in json.loads(r["metrics"] or "{}").items()}}
                      for r in hist]
    return out


# -- trade log ---------------------------------------------------------------
def get_trades(db: Database, limit: int = 200, strategy: str | None = None,
               outcome: str | None = None) -> dict:
    clauses, params = ["1=1"], []
    if strategy:
        clauses.append("strategy_id=?"); params.append(strategy)
    if outcome == "win":
        clauses.append("realized_pnl>0")
    elif outcome == "loss":
        clauses.append("realized_pnl<=0 AND status='closed'")
    sql = ("SELECT id, strategy_id, symbol, side, mode, status, size_usd, entry_ts, "
           "entry_price, exit_ts, exit_price, realized_pnl, meta_proba FROM orders "
           f"WHERE {' AND '.join(clauses)} ORDER BY entry_ts DESC LIMIT ?")
    params.append(limit)
    rows = db.query(sql, params)
    return {"trades": [{k: _clean(r[k]) for k in r.keys()} for r in rows]}


# -- scheduler control -------------------------------------------------------
def get_control(db: Database) -> dict:
    return {"state": db.get_control_state()}


def set_control(db: Database, state: str) -> dict:
    db.set_control_state(state, "set via dashboard")
    return {"state": db.get_control_state()}


# -- health ------------------------------------------------------------------
def get_health(db: Database) -> dict:
    sys_cfg = config.load_system_config()
    bar_ms = timeframe_ms(sys_cfg["data"]["timeframe"])
    now = int(time.time() * 1000)

    series = []
    max_stale = 0.0
    for r in db.series_last_ts():
        last = r["last_ts"]
        bars_late = ((now - last) / bar_ms) if last else None
        if bars_late is not None:
            max_stale = max(max_stale, bars_late)
        series.append({"symbol": r["symbol"], "last_ts": last,
                       "bars_late": _clean(bars_late)})

    alerts = db.load_alerts(limit=25)
    alert_list = [{"ts": int(a.ts), "severity": a.severity, "source": a.source,
                   "message": a.message, "delivered": int(a.delivered)}
                  for a in alerts.itertuples(index=False)]
    n_critical = int((alerts["severity"] == "critical").sum()) if not alerts.empty else 0

    last_order = db.query("SELECT MAX(entry_ts) t FROM orders")[0]["t"]
    n_models = db.query("SELECT COUNT(*) c FROM model_versions")[0]["c"]

    status = "ok"
    if max_stale >= 24 or n_critical > 0:
        status = "critical"
    elif max_stale >= 3:
        status = "warning"

    return {
        "summary": {
            "status": status,
            "max_bars_late": _clean(max_stale),
            "n_recent_alerts": len(alert_list),
            "n_critical": n_critical,
            "last_order_ts": _clean(last_order),
            "n_models": n_models,
        },
        "series": series,
        "alerts": alert_list,
    }
