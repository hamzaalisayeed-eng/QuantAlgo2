"""Meta-model: learns a signal, outputs calibrated probabilities, degenerate cases."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from meta_labeling.model import MetaModel


def _learnable(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    noise = rng.normal(size=n)
    # y depends on x -> a real, learnable signal.
    y = ((x + 0.5 * noise) > 0).astype(int)
    X = pd.DataFrame({"signal": x, "noise": noise, "junk": rng.normal(size=n)})
    return X, y


def test_predict_proba_in_range_and_learns():
    X, y = _learnable()
    m = MetaModel(params={"n_estimators": 80}, calibration="isotonic").fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X),)
    assert ((p >= 0) & (p <= 1)).all()
    assert roc_auc_score(y, p) > 0.75  # must recover the signal


def test_feature_importance_ranks_signal_above_junk():
    X, y = _learnable()
    m = MetaModel(params={"n_estimators": 120}, calibration="none").fit(X, y)
    imp = m.feature_importance()
    assert imp and imp["signal"] > imp["junk"]


def test_single_class_is_handled_gracefully():
    X = pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0)})
    y = np.ones(50, dtype=int)  # only one class
    m = MetaModel().fit(X, y)
    p = m.predict_proba(X)
    assert np.allclose(p, 1.0)


def test_threshold_decision():
    X, y = _learnable()
    m = MetaModel(params={"n_estimators": 80}, calibration="none").fit(X, y)
    d = m.predict(X, threshold=0.5)
    assert set(np.unique(d)).issubset({0, 1})
