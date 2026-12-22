"""Watch the live run: find problems and report each as one GitHub issue.

    python -m bessopt.live.health --db live/live.db            # print only
    python -m bessopt.live.health --db live/live.db --issues   # sync issues

Standard library only, plus the ``gh`` command line tool for ``--issues``.
Each kind of problem has at most one open issue. It gets a comment when the
problem changes and is closed when the problem is gone. See docs/runbook.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sqlite3
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

MARKET_TZ = ZoneInfo("Europe/Stockholm")
NAIVE, LEAR, BEST = "naive", "lear_no_wind_d0", "perfect_foresight"
LABEL = "live-alert"
WORKFLOWS = {"forecast": "live-forecast.yml", "settle": "live-settle.yml"}

FORECAST_DUE = dt.time(11, 0)  # leaves almost an hour to start a run by hand
GATE = dt.time(12, 0)
SCORE_DUE = dt.time(19, 0)  # after the last scoring slot
FILLED_DAYS = 3  # this many forecasts in a row on filled inputs

# Alert levels, chosen on the 650 backtest days; see docs/live.md. The 5-95 %
# ranges are those of the same rolling windows in the backtest.
PROFIT_DAYS, ERROR_DAYS, ERROR_LIMIT = 28, 42, 0.9


@dataclass(frozen=True)
class Problem:
    kind: str  # one open issue per kind
    state: str  # a change of state is worth a comment
    title: str
    text: str
    runbook: str  # heading in docs/runbook.md


def _pretty(day: dt.date) -> str:
    return f"{day.day} {day:%B %Y}"


# -- performance ----------------------------------------------------------


def performance(con: sqlite3.Connection) -> dict:
    """LEAR against naive and perfect foresight over the latest scored days.

    Only days on which both strategies were live count: a missed day says
    something about the operation, not about the model.
    """
    days = con.execute(
        """
        SELECT l.profit_eur AS lear, n.profit_eur AS naive, b.profit_eur AS best,
               l.mae_eur_per_mwh AS lear_mae, n.mae_eur_per_mwh AS naive_mae
        FROM daily_results l
        JOIN daily_results n ON n.delivery_date = l.delivery_date AND n.strategy = ?
        JOIN daily_results b ON b.delivery_date = l.delivery_date AND b.strategy = ?
        WHERE l.strategy = ? AND l.status = 'live' AND n.status = 'live'
        ORDER BY l.delivery_date DESC
        LIMIT ?
        """,
        (NAIVE, BEST, LEAR, max(PROFIT_DAYS, ERROR_DAYS)),
    ).fetchall()
    p, e = days[:PROFIT_DAYS], days[:ERROR_DAYS]

    def total(rows, k: int) -> float:
        return sum(r[k] for r in rows)

    def ratio(a: float, b: float) -> float | None:
        return a / b if b > 0 else None

    gain = (total(p, 0) - total(p, 1)) / len(p) if p else None
    error = ratio(total(e, 3), total(e, 4))
    return {
        "days": len(days),
        "profit_days": len(p),
        "error_days": len(e),
        "gain": gain,
        "error": error,
        "share": ratio(total(p, 0), total(p, 2)),
        "profit_alert": len(p) == PROFIT_DAYS and gain < 0,
        "error_alert": len(e) == ERROR_DAYS and error is not None and error > ERROR_LIMIT,
    }


# -- checks ---------------------------------------------------------------


def find_problems(con: sqlite3.Connection, now: dt.datetime, last_runs: dict[str, dict] | None = None) -> list[Problem]:
    """Everything wrong at ``now``. ``last_runs`` holds each job's latest
    finished GitHub run, which also covers crashes before anything was stored."""
    now = now.astimezone(MARKET_TZ)
    today, tomorrow = now.date(), now.date() + dt.timedelta(days=1)
    out = []

    for job, run in (last_runs or {}).items():
        if run["conclusion"] != "success":
            row = con.execute("SELECT status, message FROM runs WHERE run_url = ?", (run["url"],)).fetchone()
            detail = f"It reported: `{row[1]}`" if row else "It stopped before it could store a message, so see the log."
            out.append(Problem(
                f"{job}-run", "failed", f"The latest {job} run failed",
                f"[This {job} run]({run['url']}) ended with `{run['conclusion']}`. {detail}", "A run failed",
            ))

    live: dict[str, set[str]] = {}
    for day, strategy in con.execute("SELECT delivery_date, strategy FROM bids WHERE status = 'live'"):
        live.setdefault(day, set()).add(strategy)
    first = con.execute("SELECT MIN(delivery_date) FROM bids").fetchone()[0]

    def without_bid(day: dt.date) -> list[str]:
        return [s for s in (LEAR, NAIVE) if s not in live.get(str(day), ())]

    # Until tomorrow's forecast is due, a miss for today stays the open problem.
    day = tomorrow if now.time() >= FORECAST_DUE else today
    if without_bid(tomorrow) and (day == tomorrow or (first and first <= str(today))) and without_bid(day):
        names = " and ".join(without_bid(day))
        if day == today or now.time() >= GATE:
            out.append(Problem(
                "forecast", f"{day} missed", f"Forecast missed for {_pretty(day)}",
                f"No schedule was stored before the auction closed for: {names}. The day counts as missed and "
                "cannot be filled in later. What matters now is that the next day works.", "A forecast was missed",
            ))
        else:
            out.append(Problem(
                "forecast", f"{day} due", f"No forecast yet for {_pretty(day)}, deadline 11:55 today",
                f"Nothing is stored yet for: {names}. **There is still time:** start the workflow "
                "`Live forecast` by hand.", "No forecast yet",
            ))

    if first:
        due = tomorrow if now.time() >= SCORE_DUE else today
        scored = {r[0] for r in con.execute("SELECT delivery_date FROM daily_results WHERE strategy = ?", (BEST,))}
        n = (due - dt.date.fromisoformat(first)).days + 1
        open_days = [d for d in (dt.date.fromisoformat(first) + dt.timedelta(days=i) for i in range(n)) if str(d) not in scored]
        if open_days:
            out.append(Problem(
                "scoring", str(open_days[0]), f"Scoring is behind since {_pretty(open_days[0])}",
                f"{len(open_days)} delivery day(s) should have been scored by now. Nothing is lost: the next "
                "successful run scores all of them.", "Scoring is behind",
            ))

    recent = con.execute(
        "SELECT delivery_date, filled_inputs FROM bids WHERE strategy = ? AND status = 'live' "
        "ORDER BY delivery_date DESC LIMIT ?", (LEAR, FILLED_DAYS),
    ).fetchall()
    if len(recent) == FILLED_DAYS and all(r[1] for r in recent):
        out.append(Problem(
            "stale-inputs", "stale", f"LEAR has used old data {FILLED_DAYS} forecasts in a row",
            "Inputs were missing and copied from an earlier day:\n\n" + "\n".join(f"- {d}: {f}" for d, f in recent),
            "LEAR keeps using old data",
        ))

    perf = performance(con)
    if perf["profit_alert"] or perf["error_alert"]:
        lines = [
            f"- LEAR minus naive, last {perf['profit_days']} scored days: {perf['gain']:+.0f} EUR/day (alert below 0)",
            f"- LEAR error divided by naive error, last {perf['error_days']} scored days: {perf['error']:.2f} "
            f"(alert above {ERROR_LIMIT})",
        ]
        which = "+".join(k for k in ("profit", "error") if perf[f"{k}_alert"])
        out.append(Problem(
            "performance", which, "LEAR is doing worse than the backtest suggests",
            "\n".join(lines) + "\n\nNeither happened in 650 backtest days.", "LEAR is doing badly",
        ))
    return out


# -- GitHub issues --------------------------------------------------------


def gh(*args: str) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"gh {args[0]} {args[1]} failed: {r.stderr.strip()[:300]}")
    return r.stdout


def last_finished_runs(gh: Callable[..., str] = gh) -> dict[str, dict]:
    out = {}
    for job, workflow in WORKFLOWS.items():
        runs = json.loads(gh("run", "list", "--workflow", workflow, "--limit", "20", "--json", "conclusion,url"))
        # Empty means still running. Cancelled runs were replaced by a newer one.
        done = [r for r in runs if r["conclusion"] not in ("", "cancelled", "skipped")]
        if done:
            out[job] = done[0]
    return out


def _body(p: Problem, repo_url: str) -> str:
    anchor = re.sub(r"[^a-z0-9 -]", "", p.runbook.lower()).replace(" ", "-")
    return (
        f"{p.text}\n\nWhat to do: [{p.runbook}]({repo_url}/blob/main/docs/runbook.md#{anchor}). "
        f"This issue closes by itself once the problem is gone.\n\n<!-- {LABEL}: {p.kind} | {p.state} -->"
    )


def sync_issues(problems: list[Problem], repo_url: str, owner: str, gh: Callable[..., str] = gh) -> list[str]:
    """Make the open issues match ``problems``. Running it twice changes nothing."""
    marker = re.compile(rf"<!-- {LABEL}: (\S+) \| (.*?) -->")
    # Only people with write access can set labels, so strangers cannot
    # interfere by copying the marker into an issue of their own.
    listed = json.loads(gh("issue", "list", "--label", LABEL, "--state", "open", "--limit", "100", "--json", "number,body"))
    found = [(m, i["number"]) for i in listed if (m := marker.search(i["body"]))]
    issues = {m[1]: (number, m[2]) for m, number in found}
    done = []
    for p in problems:
        body = _body(p, repo_url)
        if p.kind not in issues:
            # Assigning the owner makes GitHub notify them.
            gh("label", "create", LABEL, "--color", "d73a4a", "--description", "Opened by the live run", "--force")
            gh("issue", "create", "--title", p.title, "--body", body, "--label", LABEL, "--assignee", owner)
            done.append(f"opened {p.kind}")
        elif issues[p.kind][1] != p.state:
            number = str(issues[p.kind][0])
            gh("issue", "comment", number, "--body", f"**{p.title}**\n\n{p.text}")
            gh("issue", "edit", number, "--title", p.title, "--body", body)
            done.append(f"updated {p.kind}")
    for kind in issues.keys() - {p.kind for p in problems}:
        gh("issue", "close", str(issues[kind][0]), "--comment", "The latest check no longer finds this problem.")
        done.append(f"closed {kind}")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m bessopt.live.health")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--issues", action="store_true", help="open, update and close GitHub issues")
    args = ap.parse_args()
    if not args.db.exists():
        raise SystemExit(f"{args.db} does not exist")
    con = sqlite3.connect(args.db)
    problems = find_problems(con, dt.datetime.now(dt.UTC), last_finished_runs() if args.issues else None)
    con.close()
    for p in problems:
        print(f"{p.kind}: {p.title}")
    if not problems:
        print("no problems found")
    if args.issues:
        e = os.environ
        repo_url = f"{e['GITHUB_SERVER_URL']}/{e['GITHUB_REPOSITORY']}"
        print("; ".join(sync_issues(problems, repo_url, e["GITHUB_REPOSITORY_OWNER"])) or "issues unchanged")


if __name__ == "__main__":
    main()
