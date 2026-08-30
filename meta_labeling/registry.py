"""Model version registry (brief §3.3, §3.4).

Every trained meta-model is:
  * serialized to ``models/<strategy>/<version>.joblib`` (gitignored artifacts), and
  * registered in the ``model_versions`` table with its training window, OOS
    validation metrics, and feature-importance/SHAP summary,
so degrading models are visible and the dashboard can show *why* the model
decides as it does and how versions evolved over time.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib

from common import paths
from data.storage.db import Database
from meta_labeling.model import MetaModel

MODELS_DIR = paths.ROOT / "models"


def make_version() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.gmtime())


def register_model(
    db: Database,
    model: MetaModel,
    strategy_id: str | None,
    train_start_ts: int | None,
    train_end_ts: int | None,
    metrics: dict[str, Any],
    feature_importance: dict[str, float],
    shap_summary: dict[str, float] | None = None,
    version: str | None = None,
) -> tuple[int, str, Path]:
    """Persist artifact + DB row. Returns (model_id, version, artifact_path)."""
    version = version or make_version()
    sub = strategy_id or "unified"
    out_dir = MODELS_DIR / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / f"{version}.joblib"
    joblib.dump(model, artifact_path)

    importance_blob = json.dumps({
        "gain": feature_importance,
        "shap_mean_abs": shap_summary or {},
    })
    model_id = db.insert_model_version(
        strategy_id=strategy_id,
        version=version,
        train_start_ts=train_start_ts,
        train_end_ts=train_end_ts,
        metrics_json=json.dumps(metrics),
        feature_importance_json=importance_blob,
        artifact_path=str(artifact_path),
    )
    return model_id, version, artifact_path


def load_model(artifact_path: str | Path) -> MetaModel:
    return joblib.load(artifact_path)


def load_latest_model(db: Database, strategy_id: str | None) -> MetaModel | None:
    row = db.latest_model_version(strategy_id)
    if row is None:
        return None
    return load_model(row["artifact_path"])
