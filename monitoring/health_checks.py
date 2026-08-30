"""Health checks that surface silent failures as alerts (brief §8).

Covers the failure classes the brief calls out:
  * DATA        -- stale data / missed bars / (connectivity handled in the loop).
  * META-MODEL  -- stale/missing model, prediction-confidence collapse (near-
                   constant probabilities => likely a broken feature), feature
                   pipeline producing all-NaN columns.
  * RISK        -- today's realized drawdown approaching the daily limit.

Each check returns ``(severity, source, message)`` tuples; ``run_all`` dispatches
them through the AlertDispatcher (Discord + DB). Designed to be run on a schedule
(cron / APScheduler) via ``scripts/health_check.py``.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from data.ingestion.exchange_source import timeframe_ms


def _now_ms() -> int:
    return int(time.time() * 1000)


class HealthMonitor:
    def __init__(self, db, sys_cfg: dict, dispatcher) -> None:
        self.db = db
        self.cfg = sys_cfg
        self.dispatcher = dispatcher
        self.bar_ms = timeframe_ms(sys_cfg["data"]["timeframe"])

    # -- individual checks (return list of (severity, source, message)) -------
    def check_data_freshness(self) -> list[tuple[str, str, str]]:
        out = []
        now = _now_ms()
        for row in self.db.series_last_ts():
            last = row["last_ts"]
            if last is None:
                out.append(("critical", "data", f"{row['symbol']} has no stored bars"))
                continue
            bars_late = (now - last) / self.bar_ms
            if bars_late >= 24:
                out.append(("critical", "data",
                            f"{row['symbol']} data stale by {bars_late:.0f} bars "
                            f"(last {pd.to_datetime(last, unit='ms', utc=True):%Y-%m-%d %H:%M} UTC)"))
            elif bars_late >= 3:
                out.append(("warning", "data",
                            f"{row['symbol']} data stale by {bars_late:.0f} bars"))
        return out

    def check_missing_bars(self, lookback: int | None = None,
                           tolerance: int | None = None) -> list[tuple[str, str, str]]:
        """Flag RECENT data gaps (a live-feed problem), not permanent historical
        holes. Only the last ``lookback`` bars are inspected and a small
        ``tolerance`` is allowed, so old venue outages baked into history don't
        re-alert every cycle. All affected symbols are folded into ONE message so
        a shared gap doesn't fan out into N phone notifications."""
        mcfg = self.cfg.get("monitoring", {})
        lookback = lookback if lookback is not None else int(mcfg.get("missing_bars_lookback", 48))
        tolerance = tolerance if tolerance is not None else int(mcfg.get("missing_bars_tolerance", 3))
        affected = []
        for row in self.db.series_last_ts():
            df = self.db.load_ohlcv(row["symbol"], row["timeframe"], exchange=row["exchange"])
            if df.empty:
                continue
            ts = df["ts"].to_numpy()[-lookback:]
            if len(ts) < 2:
                continue
            missing = int(((np.diff(ts) / self.bar_ms).round() - 1).clip(min=0).sum())
            if missing > tolerance:
                affected.append(f"{row['symbol']} ({missing})")
        if affected:
            return [("warning", "data",
                     f"recent data gaps in last {lookback} bars: {', '.join(affected)} "
                     "-- scheduler self-heals on the next poll; persistent gaps mean a feed issue")]
        return []

    def check_prediction_confidence(self, sample: int = 1000) -> list[tuple[str, str, str]]:
        df = pd.read_sql_query(
            "SELECT proba FROM predictions ORDER BY signal_id DESC LIMIT ?", self.db.conn, params=[sample])
        if len(df) < 50:
            return []
        std = float(df["proba"].std(ddof=0))
        if std < 0.01:
            return [("warning", "meta_model",
                     f"prediction confidence collapse: proba std={std:.4f} over "
                     f"{len(df)} preds (likely a broken/constant feature)")]
        return []

    def check_feature_nans(self, sample: int = 500, nan_frac: float = 0.95) -> list[tuple[str, str, str]]:
        rows = self.db.query(
            "SELECT features FROM features ORDER BY signal_id DESC LIMIT ?", (sample,))
        if len(rows) < 50:
            return []
        recs = [json.loads(r["features"]) for r in rows]
        X = pd.DataFrame.from_records(recs)
        out = []
        for col in X.columns:
            frac = X[col].isna().mean()
            if frac >= nan_frac:
                out.append(("warning", "meta_model",
                            f"feature '{col}' is {frac:.0%} NaN over last {len(X)} signals "
                            "(feature pipeline may be broken)"))
        return out

    def check_model_staleness(self) -> list[tuple[str, str, str]]:
        out = []
        schedule_days = int(self.cfg.get("meta_model", {}).get("retraining", {}).get("schedule_days", 7)) \
            if "meta_model" in self.cfg else 7
        # meta_model config is separate; fall back to a sane default.
        max_age_ms = schedule_days * 2 * 24 * 3600 * 1000
        now = _now_ms()
        strategies = [r["strategy_id"] for r in self.db.query(
            "SELECT DISTINCT strategy_id FROM signals")]
        for sid in strategies:
            row = self.db.latest_model_version(sid)
            if row is None:
                out.append(("warning", "meta_model", f"no trained model for '{sid}'"))
                continue
            age_days = (now - row["trained_at"]) / (24 * 3600 * 1000)
            if now - row["trained_at"] > max_age_ms:
                out.append(("warning", "meta_model",
                            f"model for '{sid}' is {age_days:.0f}d old (>{schedule_days*2}d) -- retrain due"))
        return out

    def check_daily_drawdown(self, starting_equity: float | None = None) -> list[tuple[str, str, str]]:
        start_eq = starting_equity or float(self.cfg.get("execution", {}).get("starting_equity_usd", 10_000))
        limit_pct = float(self.cfg.get("risk", {}).get("max_daily_drawdown_pct", 5.0))
        day_start = _now_ms() - 24 * 3600 * 1000
        rows = self.db.query(
            "SELECT SUM(realized_pnl) s FROM orders WHERE status='closed' AND exit_ts>=?", (day_start,))
        pnl = rows[0]["s"] or 0.0
        dd_pct = -pnl / start_eq * 100.0
        if dd_pct >= limit_pct:
            return [("critical", "risk", f"daily realized drawdown {dd_pct:.1f}% >= limit {limit_pct:.1f}%")]
        return []

    # -- orchestration --------------------------------------------------------
    def run_all(self) -> list[tuple[str, str, str]]:
        alerts: list[tuple[str, str, str]] = []
        for check in (self.check_data_freshness, self.check_missing_bars,
                      self.check_prediction_confidence, self.check_feature_nans,
                      self.check_model_staleness, self.check_daily_drawdown):
            try:
                alerts.extend(check())
            except Exception as exc:  # noqa: BLE001 - a check failing shouldn't kill the rest
                alerts.append(("warning", "monitoring", f"health check {check.__name__} errored: {exc}"))
        for severity, source, message in alerts:
            self.dispatcher.dispatch(severity, source, message)
        return alerts
