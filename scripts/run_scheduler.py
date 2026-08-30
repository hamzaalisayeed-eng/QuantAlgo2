"""Continuous PAPER-trading scheduler.

Runs the hourly bar loop, periodic health checks, and a weekly retrain -- and
keeps running until the computer is shut off or you stop it. Designed to be kept
alive by the OS (Task Scheduler / NSSM) with auto-restart; on restart the runner
rebuilds open positions from the DB.

Control (durable, cross-process -- also available from the dashboard):
  * running  -- trade normally
  * paused   -- stay alive, do not trade (the everyday "stop trading" switch)
  * stopped  -- shut this process down gracefully

Usage:
    python scripts/run_scheduler.py                 # start (state -> running)
    python scripts/run_scheduler.py --start-paused  # start idle
    # stop/pause/resume from another terminal:
    python scripts/scheduler_ctl.py pause|resume|stop|status
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apscheduler.executors.pool import ThreadPoolExecutor  # noqa: E402
from apscheduler.schedulers.background import BackgroundScheduler  # noqa: E402

from data.storage.db import Database  # noqa: E402
from execution.live_runner import LiveRunner  # noqa: E402
from monitoring.logger import get_logger  # noqa: E402

log = get_logger("scheduler")


def main() -> None:
    ap = argparse.ArgumentParser(description="Continuous paper-trading scheduler")
    ap.add_argument("--poll-min", type=float, default=5.0, help="Minutes between bar-close polls")
    ap.add_argument("--health-min", type=float, default=20.0, help="Minutes between health checks")
    ap.add_argument("--retrain-days", type=float, default=7.0, help="Days between retrains")
    ap.add_argument("--start-paused", action="store_true", help="Start idle (no trading)")
    args = ap.parse_args()

    runner = LiveRunner(mode="paper")

    # Resolve the durable control state on startup. A persisted 'stopped' becomes
    # 'paused' so an OS auto-restart comes back idle instead of exit-looping.
    prev = runner.db.get_control_state()
    start_state = "paused" if (args.start_paused or prev in ("paused", "stopped")) else "running"
    runner.db.set_control_state(start_state, "scheduler started")
    log.info("scheduler starting in state=%s (prev=%s)", start_state, prev)

    # Single-worker executor -> jobs never overlap, so the shared DB connection is
    # accessed serially (safe with check_same_thread=False).
    sched = BackgroundScheduler(
        executors={"default": ThreadPoolExecutor(1)},
        job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 120},
        timezone="UTC",
    )
    sched.add_job(runner.tick, "interval", minutes=args.poll_min, id="tick")
    sched.add_job(runner.health, "interval", minutes=args.health_min, id="health")
    sched.add_job(runner.retrain, "interval", days=args.retrain_days, id="retrain")
    sched.start()
    runner.tick()  # process immediately on startup rather than waiting a full interval
    print(f"Scheduler running (state={start_state}). Poll {args.poll_min}m, health "
          f"{args.health_min}m, retrain {args.retrain_days}d. Ctrl+C or scheduler_ctl.py stop.")

    # Main loop watches the control flag with its OWN connection (never touches the
    # worker's). Exits on 'stopped' or Ctrl+C.
    ctl = Database()
    try:
        while ctl.get_control_state() != "stopped":
            time.sleep(3)
        log.info("control state -> stopped; shutting down")
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt; shutting down")
    finally:
        sched.shutdown(wait=False)
        runner.shutdown()
        ctl.close()
        print("Scheduler stopped.")


if __name__ == "__main__":
    main()
