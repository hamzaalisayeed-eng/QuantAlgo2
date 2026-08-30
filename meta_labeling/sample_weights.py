"""Sample uniqueness weighting for overlapping labels (López de Prado Ch.4).

High-frequency signals produce triple-barrier labels whose ``[entry, exit]``
windows OVERLAP in time. Overlapping labels are not independent observations --
treating them as such over-counts redundant information and biases the model.
We down-weight each label by its **average uniqueness**: the mean, over the bars
its label spans, of ``1 / concurrency`` where concurrency is how many labels are
simultaneously "live" on that bar.

Concurrency is computed **per symbol**, because labels on different instruments
run on different price paths and never share bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def average_uniqueness(
    labels: pd.DataFrame,
    ohlcv_map: dict[str, pd.DataFrame],
) -> pd.Series:
    """Return per-signal average uniqueness in (0, 1], indexed by ``signal_id``.

    ``labels`` must carry ``signal_id, symbol, entry_ts, exit_ts``. A value near 1
    means the label barely overlaps others (highly unique); small values mean it
    is one of many concurrent, redundant labels.
    """
    required = {"signal_id", "symbol", "entry_ts", "exit_ts"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"labels missing columns for weighting: {missing}")

    out: dict[int, float] = {}
    for symbol, grp in labels.groupby("symbol"):
        df = ohlcv_map.get(symbol)
        if df is None or df.empty:
            for sid in grp["signal_id"]:
                out[int(sid)] = 1.0
            continue
        ts_arr = df["ts"].to_numpy(dtype="int64")
        pos = {int(t): i for i, t in enumerate(ts_arr)}
        n = len(ts_arr)

        # Build concurrency via a difference array over bar positions.
        inc = np.zeros(n + 1, dtype=np.int64)
        spans: list[tuple[int, int, int]] = []  # (signal_id, entry_pos, exit_pos)
        for sid, e_ts, x_ts in zip(grp["signal_id"], grp["entry_ts"], grp["exit_ts"]):
            ep = pos.get(int(e_ts))
            xp = pos.get(int(x_ts))
            if ep is None or xp is None or xp < ep:
                out[int(sid)] = 1.0
                continue
            inc[ep] += 1
            inc[xp + 1] -= 1
            spans.append((int(sid), ep, xp))
        concurrency = np.cumsum(inc[:-1])

        # Average uniqueness = mean(1/concurrency) over the label's own bars.
        for sid, ep, xp in spans:
            c = concurrency[ep: xp + 1]
            c = np.where(c < 1, 1, c)  # guard (should be >=1 over its own span)
            out[sid] = float(np.mean(1.0 / c))

    return pd.Series(out, name="uniqueness").sort_index()


def sample_weights(
    labels: pd.DataFrame,
    ohlcv_map: dict[str, pd.DataFrame],
    by_return: bool = False,
) -> pd.Series:
    """Training weights, normalized to mean 1.0.

    If ``by_return`` is True, additionally scale uniqueness by ``|realized_ret|``
    (LdP: attribute more weight to samples whose outcome carried more magnitude).
    Requires a ``realized_ret`` column in that case.
    """
    uniq = average_uniqueness(labels, ohlcv_map)
    w = uniq.copy()
    if by_return:
        ret = labels.set_index("signal_id")["realized_ret"].reindex(w.index).abs()
        w = w * ret.replace(0.0, np.nan)
        w = w.fillna(w.mean())
    # Normalize to mean 1 so weights don't change the effective learning rate.
    mean = w.mean()
    if mean and np.isfinite(mean) and mean > 0:
        w = w / mean
    return w.rename("weight")
