"""Meta-model: LightGBM classifier for P(win | signal context) + calibration.

Predicts a **calibrated probability** (not just a 0/1) so it can drive both the
bet/no-bet decision and probability-proportional sizing later (brief §3.3, §3.5).

Calibration note: we do NOT use sklearn's default CalibratedClassifierCV internal
CV, because that would shuffle time. Instead we fit the base model on the earlier
part of the training data and calibrate on a **chronological holdout** (the tail),
via ``cv="prefit"``. This keeps the whole pipeline free of random splits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV

try:
    # sklearn >=1.6: calibrate a prefit model by freezing it (cv="prefit" removed).
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover - older sklearn fallback
    FrozenEstimator = None


@dataclass
class MetaModel:
    params: dict[str, Any] = field(default_factory=dict)
    calibration: str = "isotonic"          # "isotonic" | "sigmoid" | "none"
    calib_holdout: float = 0.15            # chronological tail fraction for calibration
    feature_names: list[str] = field(default_factory=list)

    base_: LGBMClassifier | None = None
    model_: Any = None                      # calibrated estimator (or base if none)
    single_class_: int | None = None        # set if training data had one class only

    def _new_base(self) -> LGBMClassifier:
        p = {
            "n_estimators": 400, "learning_rate": 0.03, "max_depth": 5,
            "subsample": 0.8, "colsample_bytree": 0.8, "verbose": -1,
            "n_jobs": -1, "random_state": 42,
        }
        p.update(self.params or {})
        return LGBMClassifier(**p)

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "MetaModel":
        self.feature_names = list(X.columns)
        y = np.asarray(y).astype(int)

        # Degenerate case: only one class present -> predict its base rate.
        if len(np.unique(y)) < 2:
            self.single_class_ = int(y[0]) if len(y) else 0
            self.base_ = None
            self.model_ = None
            return self

        base = self._new_base()

        if self.calibration in ("isotonic", "sigmoid") and len(y) >= 200:
            cut = int(len(y) * (1.0 - self.calib_holdout))
            # Guard: both slices must contain both classes for calibration to work.
            if (cut > 50 and len(y) - cut > 20
                    and len(np.unique(y[:cut])) == 2 and len(np.unique(y[cut:])) == 2):
                sw = sample_weight[:cut] if sample_weight is not None else None
                base.fit(X.iloc[:cut], y[:cut], sample_weight=sw)
                # Freeze the prefit base so calibration fits ONLY the calibrator on
                # the chronological holdout (no refit, no random CV -> no leakage).
                frozen = FrozenEstimator(base) if FrozenEstimator is not None else base
                calib = CalibratedClassifierCV(frozen, method=self.calibration)
                # Calibrator fits unweighted: the base is already weight-fit, and a
                # frozen estimator can't consume sample_weight (avoids a spurious
                # sklearn warning and keeps calibration well-defined).
                calib.fit(X.iloc[cut:], y[cut:])
                self.base_ = base
                self.model_ = calib
                return self

        # Fallback: no calibration (either disabled or not enough data).
        base.fit(X, y, sample_weight=sample_weight)
        self.base_ = base
        self.model_ = base
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated P(win) for each row."""
        if self.single_class_ is not None:
            return np.full(len(X), float(self.single_class_))
        proba = self.model_.predict_proba(X[self.feature_names])
        # Column for class label 1.
        classes = list(self.model_.classes_)
        col = classes.index(1) if 1 in classes else 1
        return proba[:, col]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    # -- interpretability -----------------------------------------------------
    def feature_importance(self) -> dict[str, float]:
        """Gain-based importance from the base LightGBM model."""
        if self.base_ is None:
            return {}
        imp = self.base_.booster_.feature_importance(importance_type="gain")
        return {f: float(v) for f, v in zip(self.feature_names, imp)}

    def shap_summary(self, X: pd.DataFrame, max_rows: int = 2000) -> dict[str, float]:
        """Mean |SHAP| per feature (why the model takes/skips trades, brief §3.3).

        Subsamples for speed; returns {} if SHAP is unavailable or model is trivial.
        """
        if self.base_ is None:
            return {}
        try:
            import shap
        except ImportError:
            return {}
        Xs = X[self.feature_names]
        if len(Xs) > max_rows:
            Xs = Xs.iloc[np.linspace(0, len(Xs) - 1, max_rows).astype(int)]
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                explainer = shap.TreeExplainer(self.base_)
                vals = explainer.shap_values(Xs)
            if isinstance(vals, list):  # older API: [class0, class1]
                vals = vals[1]
            mean_abs = np.abs(vals).mean(axis=0)
            return {f: float(v) for f, v in zip(self.feature_names, mean_abs)}
        except Exception:
            return {}
