"""LiveRunner: the persistent paper-trading engine the scheduler drives.

Holds one long-lived SignalRouter (open positions, running hit-rate, kill-switch)
and exposes the jobs the scheduler calls:
  * ``tick``    -- pull newly-closed bars, store them, and process the new bar
                   (signals -> meta/risk -> paper orders -> exits). No-op unless
                   the control state is "running".
  * ``health``  -- run health checks and dispatch alerts.
  * ``retrain`` -- retrain the meta-models (subprocess) and hot-reload them.

Crash-safety: on construction it REBUILDS open positions and realized P&L from the
DB, so a scheduler restart resumes exactly where it left off.
"""
from __future__ import annotations

import subprocess
import sys
import time

import numpy as np

from backtesting.portfolio import risk_parity_portfolio
from common import config, paths
from data.ingestion.exchange_source import timeframe_ms
from data.storage.db import Database, now_ms
from execution.exchange_client import ExchangeClient
from execution.signal_router import SignalRouter
from monitoring.alerting import AlertDispatcher
from monitoring.health_checks import HealthMonitor
from monitoring.logger import get_logger
from strategies.registry import build_enabled_strategies

log = get_logger("scheduler")


class LiveRunner:
    def __init__(self, mode: str = "paper") -> None:
        self.sys_cfg = config.load_system_config()
        self.mm_cfg = config.load_meta_model_config()
        self.mode = mode
        dcfg = self.sys_cfg["data"]
        self.exchange = dcfg["exchange"]
        self.timeframe = dcfg["timeframe"]
        self.bar_ms = timeframe_ms(self.timeframe)
        self.bases = dcfg["universe"]
        self.symbols = [f"{b}/{dcfg['quote']}" for b in self.bases]

        self.db = Database()
        self.db.init_schema()
        self.client = ExchangeClient(self.sys_cfg, live=False)  # paper: never real orders
        self.dispatcher = AlertDispatcher.from_config(self.db)

        ohlcv_map = self.db.load_ohlcv_map(self.symbols, self.timeframe, exchange=self.exchange, with_funding=True)
        self.router = SignalRouter(self.db, self.sys_cfg, self.mm_cfg, ohlcv_map,
                                   on_alert=self.dispatcher.dispatch, mode=mode)
        self.last_ts = max((self.db.get_last_ts(self.exchange, s, self.timeframe) or 0)
                           for s in self.symbols)

        # --- crash recovery: rebuild open positions + realized P&L from the DB.
        recovered = self.router.om.recover(bars_held_of=self._bars_held_of)
        if recovered:
            self.dispatcher.dispatch("info", "scheduler",
                                     f"recovered {recovered} open position(s) after restart")
        # Restore state that would otherwise reset on restart: the strat_hitrate
        # meta feature (else NaN, a train/live skew) and the daily-drawdown baseline
        # (else the kill-switch re-anchors each restart and can't measure the day).
        self.router.seed_hitrate()
        self.router.seed_daily_baseline(self.last_ts)
        self.refresh_weights()  # deployable risk-parity sizing (task 3, DEPLOYMENT.md 0b)
        log.info("LiveRunner ready: %d symbols, last_ts=%s, recovered=%d, equity=%.0f",
                 len(self.symbols), self.last_ts, recovered, self.router.om.equity)

    def refresh_weights(self) -> None:
        """Recompute the causal risk-parity weights and hand them to the router,
        so live paper sizing tracks the deployable blend. Best-effort: a failure
        here must never stop trading (falls back to flat/neutral sizing)."""
        if not getattr(self.router, "size_by_risk_parity", False):
            return
        try:
            start_eq = float(self.sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
            rp = risk_parity_portfolio(self.db, build_enabled_strategies(),
                                       start_eq, config.round_trip_cost_frac(),
                                       long_only=config.long_only())
            if rp.get("has_data"):
                self.router.set_risk_parity_weights(rp["weights"])
                log.info("risk-parity weights: %s",
                         {k: round(v, 3) for k, v in rp["weights"].items()})
        except Exception:  # noqa: BLE001 - sizing weights are best-effort
            log.exception("refresh_weights failed; keeping flat sizing")

    def _bars_held_of(self, symbol: str, entry_ts: int) -> int:
        df = self.router.ohlcv_map.get(symbol)
        if df is None:
            return 0
        return int((df["ts"].to_numpy() > int(entry_ts)).sum())

    # -- scheduler jobs -------------------------------------------------------
    @staticmethod
    def _replay_plan(ohlcv_map: dict, signals: list, prev: int, newest: int
                     ) -> tuple[list[int], dict[int, list]]:
        """Plan the bars to replay in ``(prev, newest]`` and group signals to them.

        Returns ``(bars, sigs_by_ts)`` where ``bars`` is the ORDERED list of every
        closed-bar timestamp present in the data in that window, and ``sigs_by_ts``
        maps each timestamp to the signals fired at it. This is what makes the tick
        self-healing: after a gap (machine asleep / scheduler down) we replay *every*
        backfilled bar, so no signal or exit that occurred mid-gap is silently
        skipped. Strategies are causal, so a signal is always keyed to a bar that
        exists in the data -> every signal's bar is in ``bars``."""
        sigs_by_ts: dict[int, list] = {}
        for s in signals:
            t = int(s.ts)
            if prev < t <= newest:
                sigs_by_ts.setdefault(t, []).append(s)
        bars = sorted({int(t) for df in ohlcv_map.values()
                       for t in df["ts"].to_numpy() if prev < int(t) <= newest})
        return bars, sigs_by_ts

    def tick(self) -> None:
        """Fetch newly-closed bars and process EVERY new one in order (if running)."""
        if self.db.get_control_state() != "running":
            return
        try:
            # Self-heal: fetch enough bars to cover any gap since our last stored
            # bar (e.g. after the machine slept or the scheduler was down), not just
            # the newest few -- otherwise a downtime leaves a permanent hole. Capped
            # at the exchange page limit; longer outages need scripts/backfill.py.
            bars_behind = int((now_ms() - self.last_ts) / self.bar_ms) + 2
            fetch_n = min(max(bars_behind, 3), 1000)
            newest = self.last_ts
            for base, sym in zip(self.bases, self.symbols):
                rows = self.client.fetch_recent(base, limit=fetch_n)
                closed = [r for r in rows if r[0] + self.bar_ms <= now_ms()]
                if closed:
                    self.db.upsert_ohlcv(self.exchange, sym, self.timeframe, closed)
                    newest = max(newest, max(int(r[0]) for r in closed))

            if newest <= self.last_ts:
                return  # no new closed bar yet

            # Replay EVERY newly-closed bar in order, not just the newest. The fetch
            # above backfills bars missed while asleep/down; jumping straight to
            # `newest` would silently drop every signal AND exit that fell in the gap
            # (the bug that left the paper account frozen after overnight sleep).
            # Generating all signals once on the full (causal) frame and replaying
            # bar-by-bar introduces no lookahead: each decision/exit is indexed at
            # its own bar via the router's per-bar `on_bar`.
            prev = self.last_ts
            self.router.ohlcv_map = self.db.load_ohlcv_map(self.symbols, self.timeframe, exchange=self.exchange, with_funding=True)
            all_signals = [s for strat in build_enabled_strategies()
                           for s in strat.generate_signals(self.router.ohlcv_map)]
            bars, sigs_by_ts = self._replay_plan(self.router.ohlcv_map, all_signals, prev, newest)

            n_sig = 0
            for ts in bars:
                s_at = sigs_by_ts.get(ts, [])
                n_sig += len(s_at)
                self.router.on_bar(ts, s_at)
            self.last_ts = newest
            s = self.router.summary()
            log.info("tick bars=%d (%s..%s) new_signals=%d equity=%.0f open=%d closed=%d",
                     len(bars), prev, newest, n_sig, s["equity"], s["n_open"], s["n_closed"])
        except Exception as exc:  # noqa: BLE001 - never let a tick kill the scheduler
            log.exception("tick failed")
            self.dispatcher.dispatch("warning", "scheduler", f"tick error: {exc}")

    def health(self) -> None:
        try:
            HealthMonitor(self.db, self.sys_cfg, self.dispatcher).run_all()
        except Exception as exc:  # noqa: BLE001
            log.exception("health check failed")
            self.dispatcher.dispatch("warning", "monitoring", f"health check error: {exc}")

    def retrain(self) -> None:
        if self.db.get_control_state() == "stopped":
            return
        log.info("weekly retrain starting")
        try:
            r = subprocess.run([sys.executable, str(paths.ROOT / "scripts" / "train_meta_model.py")],
                               capture_output=True, text=True, timeout=3600)
            if r.returncode == 0:
                self.router.reload_models()
                self.refresh_weights()  # weights drift as strategy vols change
                self.dispatcher.dispatch("info", "meta_model", "scheduled retrain completed; models reloaded")
            else:
                self.dispatcher.dispatch("critical", "meta_model",
                                         f"scheduled retrain FAILED (exit {r.returncode})")
        except Exception as exc:  # noqa: BLE001
            log.exception("retrain failed")
            self.dispatcher.dispatch("critical", "meta_model", f"retrain error: {exc}")

    def shutdown(self) -> None:
        self.db.close()
