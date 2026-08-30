"""Signal router: primary signal -> meta-model -> risk manager -> order manager.

This is the execution pipeline (brief §6). It is bar-driven: a caller (the live
loop or the historical-replay simulator) feeds it one bar at a time via
``on_bar``. For that bar the router:
  1. marks/exits open positions (triple-barrier),
  2. checks the daily-drawdown kill-switch,
  3. scores each new primary signal with the strategy's meta-model, and opens a
     PAPER position when the meta-model says take AND risk limits allow.

State (open positions, realized equity, running hit-rate, kill-switch) persists
across bars, so the same router instance is reused for the whole session.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd

from common import config
from data.storage.db import Database
from execution.order_manager import OrderManager
from execution.risk_manager import RiskManager
from meta_labeling.feature_builder import HITRATE_WINDOW, FeatureBuilder
from meta_labeling.registry import load_latest_model
from meta_labeling.triple_barrier import BarrierConfig
from strategies import indicators as ind
from strategies.base_strategy import SignalEvent
from strategies.registry import build_enabled_strategies


def _default_alert(severity: str, source: str, message: str) -> None:
    print(f"  [{severity.upper()}] {source}: {message}")


class SignalRouter:
    def __init__(
        self,
        db: Database,
        sys_cfg: dict,
        mm_cfg: dict,
        ohlcv_map: dict[str, pd.DataFrame],
        on_alert: Callable[[str, str, str], None] | None = None,
        mode: str = "paper",
    ) -> None:
        self.db = db
        self.mm_cfg = mm_cfg
        self.ohlcv_map = ohlcv_map
        self.alert = on_alert or _default_alert
        self.fb = FeatureBuilder()

        self.risk = RiskManager.from_config(sys_cfg.get("risk", {}))
        start_eq = float(sys_cfg.get("execution", {}).get("starting_equity_usd", 10_000))
        # Cost per round trip depends on the execution fill mode (system.yaml
        # execution.fill_mode): taker = market orders (2x taker+slippage); maker =
        # limit entry + taker exit (cheaper). Default taker, so this is a no-op
        # unless maker is explicitly selected. NOTE: paper fills are still modeled
        # at the signal bar; the trio's ~95% maker fill rate makes that a small
        # optimism (see scripts/maker_backtest.py for the fill-aware analysis).
        cm = config.execution_cost_model()
        cost_rt = cm["maker_roundtrip"] if cm["fill_mode"] == "maker" else cm["taker_roundtrip"]
        self.om = OrderManager(db=db, starting_equity=start_eq, mode=mode,
                               cost_roundtrip=cost_rt)

        # Spot can't short -> drop short signals before they are scored/opened.
        self.long_only = config.long_only()

        dec = mm_cfg.get("decision", {})
        self.size_by_proba = bool(dec.get("size_by_probability", True))
        self.size_by_risk_parity = bool(dec.get("size_by_risk_parity", False))
        self.min_size = float(dec.get("min_size_usd", 100))
        self.max_size = float(dec.get("max_size_usd", 1000))
        self.default_threshold = float(dec.get("threshold", 0.5))

        # Current causal risk-parity weights per strategy (sum ~= 1), injected by
        # the runner from backtesting.portfolio and refreshed on retrain. Empty =
        # size flat (neutral). Applied as a multiplier in _rp_mult.
        self.rp_weights: dict[str, float] = {}

        # Per-strategy: model, barrier config, decision threshold, hit-rate memory.
        self.strategies = {s.strategy_id: s for s in build_enabled_strategies()}
        self.models = {}
        self.barrier = {}
        self.threshold = {}
        self.use_meta: dict[str, bool] = {}
        self.hitrate: dict[str, deque] = {}
        for sid, strat in self.strategies.items():
            # Per-strategy choice: some strategies (e.g. trend-following) are hurt
            # by meta-labeling and trade RAW (use_meta: false in their config).
            self.use_meta[sid] = bool(strat.config.get("use_meta", True))
            self.models[sid] = load_latest_model(db, sid) if self.use_meta[sid] else None
            self.barrier[sid] = BarrierConfig.from_configs(strat.labeling, mm_cfg.get("labeling", {}))
            self.threshold[sid] = db.get_strategy_threshold(sid) or self.default_threshold
            self.hitrate[sid] = deque(maxlen=HITRATE_WINDOW)

        # Caches (built lazily, keyed to survive growing frames in live mode).
        self._panels: dict[tuple[str, int], pd.DataFrame] = {}
        self._posmaps: dict[tuple[str, int], dict[int, int]] = {}
        self._atr: dict[tuple[str, int, int], np.ndarray] = {}

        # Kill-switch / daily tracking.
        self.kill_switch = False
        self.day_start_equity = start_eq
        self._current_day: str | None = None
        self.skips: dict[str, int] = {}

    # -- caches ---------------------------------------------------------------
    # Keyed by (symbol, len(df)) so a grown frame invalidates the old entry. In the
    # long-running scheduler len(df) increases every bar, so we EVICT the previous
    # length's entries for a symbol before caching the new one -- otherwise these
    # dicts accumulate one full-history panel per bar forever (an unbounded leak).
    def _panel(self, symbol: str) -> pd.DataFrame:
        df = self.ohlcv_map[symbol]
        key = (symbol, len(df))
        if key not in self._panels:
            for k in [k for k in self._panels if k[0] == symbol]:
                del self._panels[k]
                self._posmaps.pop(k, None)
            self._panels[key] = self.fb.global_panel(df)
            self._posmaps[key] = {int(t): i for i, t in enumerate(df["ts"].to_numpy())}
        return self._panels[key]

    def _pos(self, symbol: str, ts: int) -> int | None:
        self._panel(symbol)  # ensure posmap built
        return self._posmaps[(symbol, len(self.ohlcv_map[symbol]))].get(int(ts))

    def _atr_arr(self, symbol: str, window: int) -> np.ndarray:
        df = self.ohlcv_map[symbol]
        key = (symbol, len(df), window)
        if key not in self._atr:
            for k in [k for k in self._atr if k[0] == symbol and k[2] == window]:
                del self._atr[k]
            self._atr[key] = ind.atr(df, window).to_numpy(dtype=float)
        return self._atr[key]

    def _bump_skip(self, reason: str) -> None:
        self.skips[reason] = self.skips.get(reason, 0) + 1

    def reload_models(self) -> None:
        """Re-load the latest registered model per strategy (after a retrain)."""
        for sid in self.strategies:
            if self.use_meta.get(sid, True):
                self.models[sid] = load_latest_model(self.db, sid)

    def seed_daily_baseline(self, ref_ms: int) -> None:
        """Anchor the daily-drawdown baseline to the START of ``ref_ms``'s UTC day
        from persisted realized P&L. Without this, a mid-day restart re-anchors the
        baseline to current equity on the first bar (``_rollover_day``), silently
        discarding intraday drawdown -- so a restart loop could evade the daily
        kill-switch. Idempotent; no-op for an empty store (ref_ms<=0)."""
        if ref_ms <= 0:
            return
        day = datetime.fromtimestamp(ref_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        day_start_ms = int(datetime.strptime(day, "%Y-%m-%d")
                           .replace(tzinfo=timezone.utc).timestamp() * 1000)
        rows = self.db.query(
            "SELECT COALESCE(SUM(realized_pnl),0) p FROM orders "
            "WHERE status='closed' AND mode=? AND exit_ts < ?", (self.om.mode, day_start_ms))
        self.day_start_equity = self.om.starting_equity + float(rows[0]["p"] or 0.0)
        self._current_day = day

    def seed_hitrate(self) -> None:
        """Repopulate each strategy's recent hit-rate deque from closed paper orders
        so the ``strat_hitrate`` meta feature isn't NaN right after a restart (a
        train/live skew that shifts every probability). Uses the same
        ``win = realized_pnl > 0`` definition ``on_bar`` appends during live trading."""
        for sid, dq in self.hitrate.items():
            rows = self.db.query(
                "SELECT realized_pnl FROM orders WHERE status='closed' AND mode=? "
                "AND strategy_id=? ORDER BY exit_ts DESC LIMIT ?",
                (self.om.mode, sid, dq.maxlen))
            dq.clear()
            for r in reversed(rows):  # oldest -> newest, matching live append order
                dq.append(int((r["realized_pnl"] or 0.0) > 0))

    def set_risk_parity_weights(self, weights: dict[str, float]) -> None:
        """Inject the latest causal risk-parity weights (from the runner)."""
        self.rp_weights = {k: float(v) for k, v in (weights or {}).items()
                           if v is not None and np.isfinite(v)}

    def _rp_mult(self, strategy_id: str) -> float:
        """Position-size multiplier from the strategy's risk-parity weight.

        Weights sum to ~1 across n strategies, so an *equal* weight maps to 1.0x
        (neutral) via ``w * n``; low-vol strategies get tilted up, high-vol down.
        Clamped so one strategy can't dominate or vanish. 1.0x when disabled or no
        weight is known for this strategy."""
        if not self.size_by_risk_parity or strategy_id not in self.rp_weights:
            return 1.0
        n = len(self.rp_weights)
        if n == 0:
            return 1.0
        return float(min(max(self.rp_weights[strategy_id] * n, 0.25), 3.0))

    # -- per-bar entry point --------------------------------------------------
    def on_bar(self, bar_ts: int, signals: list[SignalEvent]) -> None:
        self._rollover_day(bar_ts)

        # 1. Exits for every symbol that has this bar.
        for symbol, df in self.ohlcv_map.items():
            pos = self._pos(symbol, bar_ts)
            if pos is None:
                continue
            row = df.iloc[pos]
            outcomes = self.om.mark_bar(symbol, bar_ts, float(row["high"]), float(row["low"]), float(row["close"]))
            for oc in outcomes:
                self.hitrate[oc.strategy_id].append(oc.win)

        # 2. Kill-switch on daily drawdown.
        if not self.kill_switch and self.risk.daily_drawdown_breached(self.om.equity, self.day_start_equity):
            self.kill_switch = True
            self.alert("critical", "risk",
                       f"KILL-SWITCH: daily drawdown breach. equity={self.om.equity:.0f} "
                       f"day_start={self.day_start_equity:.0f}")

        # 3. New signals -> score -> maybe open.
        for sig in signals:
            self._evaluate(sig, bar_ts)

    def _rollover_day(self, bar_ts: int) -> None:
        day = datetime.fromtimestamp(bar_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        if day != self._current_day:
            self._current_day = day
            self.day_start_equity = self.om.equity
            self.kill_switch = False  # limits reset each UTC day

    def _evaluate(self, sig: SignalEvent, bar_ts: int) -> None:
        if sig.strategy_id not in self.threshold:
            # Signal for a strategy this router wasn't built with (e.g. its config
            # was enabled while the scheduler was running). Skip cleanly instead of
            # KeyError-ing the whole tick; the new strategy trades after a restart.
            self._bump_skip("unknown_strategy"); return

        if self.long_only and sig.side < 0:
            self._bump_skip("short_blocked_long_only"); return  # spot: no shorting

        if self.om.open_symbols(sig.symbol):
            self._bump_skip("symbol_already_open"); return  # one position per symbol

        pos = self._pos(sig.symbol, sig.ts)
        if pos is None:
            self._bump_skip("bar_not_found"); return

        use_meta = self.use_meta.get(sig.strategy_id, True)
        thr = self.threshold[sig.strategy_id]
        if use_meta:
            model = self.models.get(sig.strategy_id)
            if model is None:
                self._bump_skip("no_model"); return
            # Assemble the feature row (same schema as training) from the cached panel.
            panel = self._panel(sig.symbol)
            feat = panel.iloc[pos].to_dict()
            feat.update(sig.context or {})
            feat["sig_side"] = float(sig.side)
            feat["sig_strength"] = float(sig.strength) if sig.strength is not None else np.nan
            hr = self.hitrate[sig.strategy_id]
            feat["strat_hitrate"] = float(np.mean(hr)) if len(hr) else np.nan
            row = pd.DataFrame([feat]).reindex(columns=model.feature_names)
            proba = float(model.predict_proba(row)[0])
            if proba < thr:
                self._bump_skip("meta_reject"); return
            desired = self._size(proba, thr)
        else:
            # RAW strategy: take every signal, fixed max-size (no meta probability).
            proba = float("nan")
            desired = self.max_size

        # Tilt by the strategy's current risk-parity weight (deployable blend).
        desired *= self._rp_mult(sig.strategy_id)

        # Risk gate + sizing.
        exposure = self.om.exposure_by_strategy(sig.strategy_id)
        ok, reason = self.risk.can_open(
            kill_switch=self.kill_switch, n_open=len(self.om.positions), strategy_exposure_usd=exposure)
        if not ok:
            self._bump_skip(reason or "risk_block"); return

        size = self.risk.clamp_size(desired, exposure)
        if size <= 0:
            self._bump_skip("zero_size"); return

        cfg = self.barrier[sig.strategy_id]
        df = self.ohlcv_map[sig.symbol]
        entry_price = float(df["close"].iloc[pos])   # paper: enter at signal-bar close
        atr_val = self._atr_arr(sig.symbol, cfg.atr_window)[pos]
        if not np.isfinite(atr_val) or atr_val <= 0 or entry_price <= 0:
            self._bump_skip("bad_atr"); return
        pt = entry_price + sig.side * cfg.profit_take_atr * atr_val
        sl = entry_price - sig.side * cfg.stop_loss_atr * atr_val

        self.om.open(
            signal_id=None, strategy_id=sig.strategy_id, symbol=sig.symbol, side=sig.side,
            size_usd=size, entry_ts=bar_ts, entry_price=entry_price, pt_price=pt, sl_price=sl,
            max_holding_bars=cfg.max_holding_bars, meta_proba=proba,
        )

    def _size(self, proba: float, threshold: float) -> float:
        """Probability-proportional sizing between min and max (brief §3.5)."""
        if not self.size_by_proba:
            return self.max_size
        span = max(1.0 - threshold, 1e-6)
        frac = min(max((proba - threshold) / span, 0.0), 1.0)
        return self.min_size + frac * (self.max_size - self.min_size)

    # -- reporting ------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "equity": self.om.equity,
            "realized_pnl": self.om.realized_pnl,
            "n_closed": self.om.n_closed,
            "n_open": len(self.om.positions),
            "kill_switch": self.kill_switch,
            "skips": dict(sorted(self.skips.items(), key=lambda kv: -kv[1])),
        }
