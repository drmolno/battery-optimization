"""Command line: ``python -m bessopt.live forecast`` or ``... settle``.

The delivery day is always tomorrow; there is deliberately no option to choose
another one. Exit code 1 means the run failed or was refused.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from bessopt.config import CACHE_DIR, PROJECT_ROOT
from bessopt.live.jobs import Job
from bessopt.live.store import Store


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m bessopt.live")
    ap.add_argument("job", choices=["forecast", "settle"])
    ap.add_argument("--db", type=Path, default=PROJECT_ROOT / "live" / "live.db", help="public results")
    ap.add_argument("--prices-db", type=Path, default=CACHE_DIR / "prices.db", help="private prices")
    args = ap.parse_args()
    store = Store(args.db, args.prices_db)
    try:
        status = getattr(Job(store), args.job)()
    finally:
        store.close()
    return int(status in ("failed", "refused"))


if __name__ == "__main__":
    raise SystemExit(main())
