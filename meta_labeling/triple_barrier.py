"""Triple-barrier labeling -- the meta-model's target (brief §3.1).

For each primary signal we simulate the trade it implies and record whether it
would have hit a **profit-take** barrier before a **stop-loss** or a **vertical**
(time) barrier. The meta-label is binary: 1 iff PT was hit first.

Key correctness choices:
* Barriers are **volatility-scaled** (ATR at the decision bar), not fixed %,
  because crypto vol is regime-dependent.
* Entry is the **next bar's open** (bar i+1) -- consistent with the primary
  strategies' lookahead convention, so the label never uses info from the bar
  that generated the signal.
* Same-bar PT & SL touch is resolved **pessimistically as SL-first** (we cannot
  know intrabar order; assuming the loss is the conservative choice).
* Signals whose full horizon isn't observable yet (too close to "now") and that
  don't hit a barrier within the available data are **dropped** -- their outcome
  is genuinely unknown.
* ``label_end_ts`` (the exit time) is recorded because purge/embargo in
  walk-forward CV keys off the label's information window ``[entry_ts, exit_ts]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from strategies import indicators as ind


@dataclass(frozen=True)
class BarrierConfig:
    profit_take_atr: float = 2.0
    stop_loss_atr: float = 1.5
    max_holding_bars: int = 24
    atr_window: int = 14

    @classmethod
    def from_configs(cls, strategy_cfg: dict, meta_labeling_cfg: dict) -> "BarrierConfig":
        """Per-strategy labeling overrides falling back to meta_model.yaml."""
        base = dict(meta_labeling_cfg or {})
        base.update(strategy_cfg or {})  # strategy-specific wins
        return cls(
            profit_take_atr=float(base.get("profit_take_atr", 2.0)),
            stop_loss_atr=float(base.get("stop_loss_atr", 1.5)),
            max_holding_bars=int(base.get("max_holding_bars", 24)),
            atr_window=int(base.get("atr_window", 14)),
        )


# Columns produced per labeled signal.
LABEL_COLUMNS = [
    "signal_id", "label", "realized_ret", "barrier_hit",
    "entry_ts", "exit_ts", "pt_price", "sl_price", "label_end_ts",
]


def _label_one(
    side: int,
    entry_pos: int,
    n: int,
    cfg: BarrierConfig,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr_val: float,
) -> dict[str, Any] | None:
    """Resolve one signal's triple barrier. Returns None if unresolvable."""
    entry_price = open_[entry_pos]
    if not np.isfinite(entry_price) or entry_price <= 0 or not np.isfinite(atr_val) or atr_val <= 0:
        return None

    pt_offset = cfg.profit_take_atr * atr_val
    sl_offset = cfg.stop_loss_atr * atr_val
    if side == 1:
        pt_price, sl_price = entry_price + pt_offset, entry_price - sl_offset
    else:
        pt_price, sl_price = entry_price - pt_offset, entry_price + sl_offset

    horizon_pos = entry_pos + cfg.max_holding_bars
    last_scan = min(horizon_pos, n - 1)

    barrier = None
    exit_pos = None
    exit_price = None
    for j in range(entry_pos, last_scan + 1):
        hi, lo = high[j], low[j]
        if side == 1:
            pt_hit, sl_hit = hi >= pt_price, lo <= sl_price
        else:
            pt_hit, sl_hit = lo <= pt_price, hi >= sl_price
        if pt_hit and sl_hit:
            barrier, exit_pos, exit_price = "sl", j, sl_price  # pessimistic
            break
        if pt_hit:
            barrier, exit_pos, exit_price = "pt", j, pt_price
            break
        if sl_hit:
            barrier, exit_pos, exit_price = "sl", j, sl_price
            break

    if barrier is None:
        # No barrier touched within the scanned window.
        if horizon_pos > n - 1:
            return None  # horizon not fully observable yet -> unknown outcome, drop
        barrier, exit_pos, exit_price = "vertical", horizon_pos, close[horizon_pos]

    realized_ret = side * (exit_price / entry_price - 1.0)
    return {
        "label": 1 if barrier == "pt" else 0,
        "realized_ret": float(realized_ret),
        "barrier_hit": barrier,
        "entry_pos": entry_pos,
        "exit_pos": exit_pos,
        "pt_price": float(pt_price),
        "sl_price": float(sl_price),
    }


def label_signals(
    signals: pd.DataFrame,
    ohlcv_map: dict[str, pd.DataFrame],
    cfg_for: "dict[str, BarrierConfig] | BarrierConfig",
) -> pd.DataFrame:
    """Label a batch of signals with the triple-barrier method.

    Parameters
    ----------
    signals : DataFrame with at least ``id, strategy_id, symbol, ts, side``.
    ohlcv_map : {symbol: OHLCV DataFrame} carrying a ``ts`` column (epoch ms).
    cfg_for : a single BarrierConfig for all, or a {strategy_id: BarrierConfig}.

    Returns a DataFrame with ``LABEL_COLUMNS`` (one row per resolvable signal).
    """
    # Cache per (symbol, atr_window): the ATR array + ts->position lookup.
    panel_cache: dict[tuple[str, int], dict[str, Any]] = {}

    def _panel(symbol: str, atr_window: int) -> dict[str, Any] | None:
        key = (symbol, atr_window)
        if key not in panel_cache:
            df = ohlcv_map.get(symbol)
            if df is None or df.empty:
                panel_cache[key] = None
            else:
                panel_cache[key] = {
                    "open": df["open"].to_numpy(dtype=float),
                    "high": df["high"].to_numpy(dtype=float),
                    "low": df["low"].to_numpy(dtype=float),
                    "close": df["close"].to_numpy(dtype=float),
                    "atr": ind.atr(df, atr_window).to_numpy(dtype=float),
                    "ts": df["ts"].to_numpy(dtype="int64"),
                    "pos": {int(t): i for i, t in enumerate(df["ts"].to_numpy())},
                }
        return panel_cache[key]

    rows: list[dict[str, Any]] = []
    for r in signals.itertuples(index=False):
        cfg = cfg_for[r.strategy_id] if isinstance(cfg_for, dict) else cfg_for
        panel = _panel(r.symbol, cfg.atr_window)
        if panel is None:
            continue
        pos = panel["pos"].get(int(r.ts))
        if pos is None:
            continue
        entry_pos = pos + 1
        n = len(panel["ts"])
        if entry_pos >= n:
            continue
        res = _label_one(
            int(r.side), entry_pos, n, cfg,
            panel["open"], panel["high"], panel["low"], panel["close"],
            panel["atr"][pos],  # ATR at the DECISION bar (known at signal time)
        )
        if res is None:
            continue
        rows.append({
            "signal_id": int(r.id),
            "label": res["label"],
            "realized_ret": res["realized_ret"],
            "barrier_hit": res["barrier_hit"],
            "entry_ts": int(panel["ts"][res["entry_pos"]]),
            "exit_ts": int(panel["ts"][res["exit_pos"]]),
            "pt_price": res["pt_price"],
            "sl_price": res["sl_price"],
            "label_end_ts": int(panel["ts"][res["exit_pos"]]),
        })

    return pd.DataFrame(rows, columns=LABEL_COLUMNS)
