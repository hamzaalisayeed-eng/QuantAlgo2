"""Purged + embargoed walk-forward cross-validation (brief §1, §3.4).

WHY THIS EXISTS / GOLDEN RULE
-----------------------------
Triple-barrier labels span a window ``[entry_ts, label_end_ts]``. A naive
train/test split (random OR even a plain chronological cut) leaks: a training
label whose window reaches into the test period was partly "decided" by test-era
price action, and serial correlation smears information across the boundary. We
therefore use **expanding-window walk-forward** folds (train is always strictly
in the past of the test block) with two protections from López de Prado:

* **PURGE**  -- drop any training sample whose label window overlaps the test
  period (``label_end_ts >= test_start``).
* **EMBARGO** -- additionally drop training samples whose label ends within an
  ``embargo`` gap just before the test starts, to kill boundary leakage from
  autocorrelation.

Combined rule to KEEP a training sample for a test block starting at
``test_start``:  ``label_end_ts < test_start - embargo``.

NEVER use a random split anywhere in the meta-labeling pipeline. This module is
the single place that logic lives; ``tests/test_purged_cv.py`` asserts no leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class PurgedWalkForwardCV:
    """Expanding-window walk-forward splitter with purge + embargo.

    Parameters
    ----------
    n_splits : number of contiguous test blocks (yields ``n_splits - 1`` folds;
        the earliest block is never a test set because it has no past to train on).
    embargo : gap, in the SAME units as the timestamps passed to ``split`` (epoch
        ms here), enforced between the end of a training label and the test start.
    """

    n_splits: int = 6
    embargo: int = 0

    @classmethod
    def from_bars(cls, n_splits: int, embargo_bars: int, bar_ms: int) -> "PurgedWalkForwardCV":
        return cls(n_splits=n_splits, embargo=int(embargo_bars) * int(bar_ms))

    def split(self, t0: np.ndarray, t1: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield ``(train_idx, test_idx)`` index arrays into the sample arrays.

        Parameters
        ----------
        t0 : per-sample event/decision time (used to order samples into folds).
        t1 : per-sample label-end time (``label_end_ts``; drives purge/embargo).
        Indices returned are positions into the ORIGINAL (unsorted) arrays.
        """
        t0 = np.asarray(t0)
        t1 = np.asarray(t1)
        n = len(t0)
        if n == 0 or self.n_splits < 2:
            return

        order = np.argsort(t0, kind="mergesort")  # stable chronological order
        blocks = np.array_split(order, self.n_splits)

        for k in range(1, len(blocks)):
            test_idx = blocks[k]
            if len(test_idx) == 0:
                continue
            test_start = t0[test_idx].min()

            # Candidate training samples = everything in earlier blocks.
            candidates = np.concatenate(blocks[:k]) if k > 0 else np.array([], dtype=int)
            if len(candidates) == 0:
                continue

            # PURGE + EMBARGO: keep only labels that fully closed before the
            # embargoed test boundary.
            keep = t1[candidates] < (test_start - self.embargo)
            train_idx = candidates[keep]
            if len(train_idx) == 0:
                continue
            yield train_idx, test_idx
