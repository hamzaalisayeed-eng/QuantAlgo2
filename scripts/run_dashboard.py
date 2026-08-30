"""Launch the QuantAlgo dashboard (FastAPI + served single-page frontend).

Usage:
    python scripts/run_dashboard.py                 # http://127.0.0.1:8000
    python scripts/run_dashboard.py --port 8080
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the dashboard server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="Auto-reload on code changes (dev)")
    args = ap.parse_args()
    print(f"QuantAlgo Terminal -> http://{args.host}:{args.port}")
    uvicorn.run("backend.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
