"""Control the running scheduler from the command line (also doable in the dashboard).

    python scripts/scheduler_ctl.py status
    python scripts/scheduler_ctl.py pause     # stop trading, stay alive
    python scripts/scheduler_ctl.py resume    # trade again
    python scripts/scheduler_ctl.py stop       # shut the scheduler process down
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.storage.db import Database  # noqa: E402

_ACTIONS = {"pause": "paused", "resume": "running", "stop": "stopped"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ({"status"} | set(_ACTIONS)):
        print("usage: scheduler_ctl.py [status|pause|resume|stop]"); return
    action = sys.argv[1]
    with Database() as db:
        db.init_schema()
        if action == "status":
            print(f"scheduler control state: {db.get_control_state()}")
            return
        db.set_control_state(_ACTIONS[action], f"set via CLI: {action}")
        print(f"control state -> {_ACTIONS[action]}")


if __name__ == "__main__":
    main()
