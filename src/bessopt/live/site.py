"""Build the public status page from ``live.db``.

    python -m bessopt.live.site --db live/live.db --out _site

Standard library only, so the page can be built without installing the
project. It reads the public database alone, which holds no market prices.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from pathlib import Path

from bessopt.live.health import ERROR_DAYS, ERROR_LIMIT, MARKET_TZ, PROFIT_DAYS, performance

TEMPLATE = Path(__file__).with_name("site.html")
DAYS_WITH_DETAIL = 60
RUNS_SHOWN = 12
# Same model on the README's 650 backtest days; see docs/live.md.
BACKTEST = {"eur_per_day": 1463, "share": 0.807, "naive_eur_per_day": 1221, "naive_share": 0.67}
# 5 % and 95 % points of the same rolling windows in the backtest.
RANGES = {"gain": (88, 518), "share": (0.66, 0.90), "error": (0.61, 0.83)}


def _clock(utc_text: str) -> str:
    t = dt.datetime.fromisoformat(utc_text.replace("Z", "+00:00"))
    return t.astimezone(MARKET_TZ).strftime("%H:%M")


def collect(con: sqlite3.Connection) -> dict:
    """Everything the page shows, as plain JSON types."""
    con.row_factory = sqlite3.Row

    def rows(sql: str, *args) -> list[dict]:
        return [dict(r) for r in con.execute(sql, args)]

    bids = rows(
        "SELECT delivery_date, strategy, status, created_at, train_cutoff, filled_inputs, code_version "
        "FROM bids ORDER BY delivery_date, strategy"
    )
    results = rows(
        "SELECT delivery_date, strategy, status, profit_eur, discharged_mwh, mae_eur_per_mwh "
        "FROM daily_results ORDER BY delivery_date, strategy"
    )
    details: dict[str, dict] = {}
    for day in sorted({b["delivery_date"] for b in bids if b["status"] == "live"})[-DAYS_WITH_DETAIL:]:
        power: dict[str, list] = {}
        times: list[str] = []
        for r in rows(
            "SELECT strategy, period_start, discharge_mw - charge_mw AS net FROM schedules "
            "WHERE delivery_date = ? ORDER BY strategy, period_start", day
        ):
            power.setdefault(r["strategy"], []).append(round(r["net"], 2))
            if len(power) == 1:
                times.append(_clock(r["period_start"]))
        forecast = rows(
            "SELECT price_eur_per_mwh AS p FROM forecasts WHERE delivery_date = ? ORDER BY period_start", day
        )
        details[day] = {"times": times, "power": power, "forecast": [round(r["p"], 1) for r in forecast]}
    # First time each input was seen, against the gate closure of that day.
    inputs = rows(
        "SELECT c.delivery_date, c.series, MIN(CASE WHEN c.available = 1 THEN c.checked_at END) AS seen_at, "
        "MAX(c.checked_at) AS last_check FROM input_checks c GROUP BY c.delivery_date, c.series "
        "ORDER BY c.delivery_date"
    )
    runs = rows(
        "SELECT job, delivery_date, finished_at, status, message, run_url FROM runs ORDER BY finished_at DESC LIMIT ?",
        RUNS_SHOWN,
    )
    check = performance(con) | {
        "ranges": RANGES, "profit_window": PROFIT_DAYS, "error_window": ERROR_DAYS, "error_limit": ERROR_LIMIT,
    }
    return {
        "bids": bids, "results": results, "details": details, "inputs": inputs, "runs": runs,
        "backtest": BACKTEST, "check": check,
    }


def render(data: dict) -> str:
    # "<" is escaped so that no stored text can close the script element.
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", payload, 1)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m bessopt.live.site")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("_site"))
    args = ap.parse_args()
    if not args.db.exists():
        raise SystemExit(f"{args.db} does not exist")
    con = sqlite3.connect(args.db)
    data = collect(con)
    con.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(render(data), encoding="utf-8")
    (args.out / "live.db").write_bytes(args.db.read_bytes())


if __name__ == "__main__":
    main()
