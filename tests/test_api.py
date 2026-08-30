"""Dashboard API: endpoints return well-formed, JSON-safe payloads.

Uses FastAPI's TestClient against the real project DB (populated by the earlier
pipeline). Assertions are structural (shape/keys/no-NaN) so they don't depend on
exact numbers. Endpoints that need data are skipped gracefully if the DB is empty.
"""
from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from backend.api.app import app

client = TestClient(app)


def _no_nan(obj):
    """Recursively assert there are no NaN/Inf floats (invalid JSON)."""
    if isinstance(obj, float):
        assert math.isfinite(obj), "NaN/Inf leaked into a JSON response"
    elif isinstance(obj, dict):
        for v in obj.values():
            _no_nan(v)
    elif isinstance(obj, list):
        for v in obj:
            _no_nan(v)


def test_health_endpoint():
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.json()
    assert "summary" in d and d["summary"]["status"] in ("ok", "warning", "critical")
    assert "series" in d and "alerts" in d
    _no_nan(d)


def test_overview_endpoint():
    r = client.get("/api/overview")
    assert r.status_code == 200
    d = r.json()
    _no_nan(d)
    if d.get("has_data"):
        assert "raw" in d and "meta" in d
        assert "metrics" in d["meta"] and "equity" in d["meta"]
        assert isinstance(d["meta"]["equity"], list)


def test_strategies_endpoint():
    r = client.get("/api/strategies")
    assert r.status_code == 200
    d = r.json()
    _no_nan(d)
    assert "strategies" in d and isinstance(d["strategies"], list)


def test_trades_endpoint_and_json_serialisable():
    r = client.get("/api/trades?limit=10")
    assert r.status_code == 200
    d = r.json()
    _no_nan(d)
    assert "trades" in d
    json.dumps(d)  # must be strictly serialisable


def test_meta_endpoint_shape():
    strategies = client.get("/api/strategies").json()["strategies"]
    modeled = [s for s in strategies if s.get("has_model")]
    if not modeled:
        pytest.skip("no trained models in DB")
    sid = modeled[0]["id"]
    d = client.get(f"/api/meta/{sid}").json()
    _no_nan(d)
    assert d["has_data"] is True
    assert "calibration" in d and "feature_importance" in d and "precision_recall" in d


def test_live_paper_endpoint():
    r = client.get("/api/live")
    assert r.status_code == 200
    d = r.json()
    _no_nan(d)
    assert "has_data" in d and "equity" in d and "open_positions" in d
    assert isinstance(d["equity"], list) and isinstance(d["open_positions"], list)
    json.dumps(d)  # strictly serialisable


def test_control_endpoints():
    # Read current, flip to paused and back, reject invalid.
    assert client.get("/api/control").json()["state"] in ("running", "paused", "stopped")
    assert client.post("/api/control/paused").json()["state"] == "paused"
    assert client.post("/api/control/running").json()["state"] == "running"
    assert client.post("/api/control/nonsense").status_code == 400


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "QUANT" in r.text
