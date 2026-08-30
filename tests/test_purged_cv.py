"""Purged + embargoed walk-forward CV: the explicit leakage test (brief §1).

We construct samples with known, overlapping label windows and assert that NO
training sample's label window reaches into (or within the embargo gap of) its
test block. If purge/embargo were broken, these assertions fail.
"""
from __future__ import annotations

import numpy as np

from meta_labeling.validation import PurgedWalkForwardCV

HOUR_MS = 3_600_000


def _samples(n=120, label_span_bars=5):
    """n samples, one per hour; each label window spans `label_span_bars` hours."""
    t0 = 1_600_000_000_000 + np.arange(n) * HOUR_MS
    t1 = t0 + label_span_bars * HOUR_MS
    return t0, t1


def test_no_training_label_overlaps_test_block():
    t0, t1 = _samples(n=120, label_span_bars=5)
    cv = PurgedWalkForwardCV(n_splits=6, embargo=0)
    folds = list(cv.split(t0, t1))
    assert folds, "expected at least one fold"
    for train_idx, test_idx in folds:
        test_start = t0[test_idx].min()
        # PURGE guarantee: every training label closed before the test starts.
        assert np.all(t1[train_idx] < test_start), "purge failed: a train label overlaps test"
        # Walk-forward guarantee: training is strictly in the past.
        assert np.all(t0[train_idx] < test_start)


def test_embargo_widens_the_gap():
    t0, t1 = _samples(n=120, label_span_bars=1)
    embargo = 10 * HOUR_MS
    cv = PurgedWalkForwardCV(n_splits=6, embargo=embargo)
    for train_idx, test_idx in cv.split(t0, t1):
        test_start = t0[test_idx].min()
        # With embargo, labels must end at least `embargo` before test start.
        assert np.all(t1[train_idx] < test_start - embargo)


def test_embargo_removes_more_than_no_embargo():
    t0, t1 = _samples(n=200, label_span_bars=1)
    n_no = sum(len(tr) for tr, _ in PurgedWalkForwardCV(6, embargo=0).split(t0, t1))
    n_emb = sum(len(tr) for tr, _ in PurgedWalkForwardCV(6, embargo=20 * HOUR_MS).split(t0, t1))
    assert n_emb < n_no, "embargo should drop additional near-boundary train samples"


def test_positive_control_overlapping_label_is_purged():
    # A single long-lived label that overlaps every later block must never appear
    # in training for those blocks.
    t0, t1 = _samples(n=60, label_span_bars=1)
    t1[0] = t0[-1] + HOUR_MS  # sample 0's label spans the ENTIRE series
    cv = PurgedWalkForwardCV(n_splits=6, embargo=0)
    for train_idx, _ in cv.split(t0, t1):
        assert 0 not in set(train_idx), "the all-spanning label leaked into training"


def test_first_block_is_never_a_test_set():
    t0, t1 = _samples(n=60)
    cv = PurgedWalkForwardCV(n_splits=6, embargo=0)
    blocks = np.array_split(np.argsort(t0), 6)
    first_block = set(blocks[0].tolist())
    for _, test_idx in cv.split(t0, t1):
        assert not (set(test_idx.tolist()) & first_block)


def test_from_bars_constructor():
    cv = PurgedWalkForwardCV.from_bars(n_splits=6, embargo_bars=24, bar_ms=HOUR_MS)
    assert cv.embargo == 24 * HOUR_MS
