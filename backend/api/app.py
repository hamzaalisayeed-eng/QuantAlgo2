"""FastAPI backend for the QuantAlgo dashboard (Phase 7).

Serves JSON endpoints (backed by backend.api.service) plus the static single-page
frontend. A fresh SQLite connection is opened per request because sqlite3
connections are not safe to share across threads.

Run: python scripts/run_dashboard.py   (or: uvicorn backend.api.app:app)
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api import service
from common import paths
from data.storage.db import Database

app = FastAPI(title="QuantAlgo Terminal", docs_url="/api/docs")

FRONTEND_DIR = paths.ROOT / "frontend"


def _with_db(fn):
    db = Database()
    try:
        return fn(db)
    finally:
        db.close()


@app.get("/api/overview")
def overview():
    return _with_db(service.get_overview)


@app.get("/api/strategies")
def strategies():
    return _with_db(service.get_strategies)


@app.get("/api/strategy/{sid}")
def strategy_detail(sid: str):
    return _with_db(lambda db: service.get_strategy_detail(db, sid))


@app.get("/api/meta/{sid}")
def meta_diagnostics(sid: str):
    return _with_db(lambda db: service.get_meta_diagnostics(db, sid))


@app.get("/api/trades")
def trades(limit: int = Query(200, le=1000), strategy: str | None = None, outcome: str | None = None):
    return _with_db(lambda db: service.get_trades(db, limit=limit, strategy=strategy, outcome=outcome))


@app.get("/api/live")
def live_paper():
    return _with_db(service.get_live_paper)


@app.get("/api/health")
def health():
    return _with_db(service.get_health)


@app.get("/api/control")
def control():
    return _with_db(service.get_control)


@app.post("/api/control/{state}")
def set_control(state: str):
    # Local, user-initiated control of the paper scheduler (pause/resume/stop).
    if state not in ("running", "paused", "stopped"):
        raise HTTPException(status_code=400, detail="state must be running|paused|stopped")
    return _with_db(lambda db: service.set_control(db, state))


# -- static frontend ----------------------------------------------------------
@app.get("/")
def index():
    idx = FRONTEND_DIR / "index.html"
    if not idx.exists():
        return JSONResponse({"error": "frontend not built"}, status_code=404)
    return FileResponse(idx)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
