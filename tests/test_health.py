"""The watcher: what counts as a problem, and at most one issue for each."""

import datetime as dt
import json
import re
import subprocess
import sys

import pandas as pd
import pytest
from test_live import DAY, ONE, world  # noqa: F401  (fixture)

from bessopt.config import MARKET_TZ, PROJECT_ROOT
from bessopt.live import health
from bessopt.live.health import find_problems, performance, sync_issues
from bessopt.live.jobs import BENCHMARK, LEAR_NAME, NAIVE

URL = "https://github.com/me/repo"


def at(day: dt.date, clock: str) -> dt.datetime:
    return pd.Timestamp(f"{day} {clock}", tz=MARKET_TZ).to_pydatetime()


def states(world, day, clock, runs=None):  # noqa: F811
    return {p.kind: p.state for p in find_problems(world.store.live, at(day, clock), runs)}


class FakeGitHub:
    """Keeps issues in memory and answers the few gh commands we use."""

    def __init__(self):
        self.issues, self.calls = {}, []

    def __call__(self, *args):
        self.calls.append(args)
        opt = {a: args[i + 1] for i, a in enumerate(args[:-1]) if a.startswith("--")}
        if args[:2] == ("issue", "list"):
            return json.dumps([{"number": n, "body": i["body"]} for n, i in self.issues.items() if i["open"]])
        if args[:2] == ("issue", "create"):
            self.issues[len(self.issues) + 1] = {"title": opt["--title"], "body": opt["--body"], "open": True, "comments": 0}
        elif args[:2] == ("issue", "edit"):
            self.issues[int(args[2])] |= {"title": opt["--title"], "body": opt["--body"]}
        elif args[:2] == ("issue", "comment"):
            self.issues[int(args[2])]["comments"] += 1
        elif args[:2] == ("issue", "close"):
            self.issues[int(args[2])]["open"] = False
        return ""


# -- forecasts ------------------------------------------------------------


def test_names_match_the_jobs():
    assert (health.NAIVE, health.LEAR, health.BEST) == (NAIVE, LEAR_NAME, BENCHMARK)


def test_healthy_day_has_no_problems(world):  # noqa: F811
    world.job().forecast()
    assert states(world, DAY - ONE, "11:07") == {}
    world.at(DAY, 1.5).job().settle()
    assert states(world, DAY - ONE, "19:07") == {}
    assert states(world, DAY, "10:59") == {}  # the next forecast is not due yet


def test_missing_forecast_is_first_due_then_missed(world):  # noqa: F811
    world.job().forecast()
    world.at(DAY, 1.5).job().settle()
    assert states(world, DAY, "11:07") == {"forecast": f"{DAY + ONE} due"}
    assert states(world, DAY, "12:07") == {"forecast": f"{DAY + ONE} missed"}
    # Still open the next morning, whether or not a job has recorded the miss ...
    assert states(world, DAY + ONE, "08:00")["forecast"] == f"{DAY + ONE} missed"
    world.at(DAY + ONE, 1.5).job().settle()
    assert states(world, DAY + ONE, "08:00") == {"forecast": f"{DAY + ONE} missed"}
    # ... and gone as soon as the next forecast is stored.
    world.at(DAY + 2 * ONE, -1.5).job().forecast()
    assert states(world, DAY + ONE, "10:40") == {}


def test_one_missing_strategy_is_enough(world):  # noqa: F811
    world.edit = lambda i: i.__class__(i.prices, i.neighbours, i.load_fc, i.wind_fc, {"SE3": RuntimeError("x")})
    world.job().forecast()
    [p] = [p for p in find_problems(world.store.live, at(DAY - ONE, "12:07")) if p.kind == "forecast"]
    assert LEAR_NAME in p.text and NAIVE not in p.text


def test_nothing_ever_stored_is_reported(world):  # noqa: F811
    assert states(world, DAY, "08:00") == {}
    assert states(world, DAY, "12:07") == {"forecast": f"{DAY + ONE} missed"}


# -- scoring, runs, inputs ------------------------------------------------


def test_scoring_is_due_at_19(world):  # noqa: F811
    world.job().forecast()
    assert "scoring" not in states(world, DAY - ONE, "18:59")
    assert states(world, DAY - ONE, "19:07")["scoring"] == str(DAY)
    # A watcher that runs after days of silence still names the first open day.
    assert states(world, DAY + 5 * ONE, "09:00")["scoring"] == str(DAY)


def test_failed_run_is_reported_even_if_it_stored_nothing(world):  # noqa: F811
    world.job().forecast()
    runs = {"forecast": {"conclusion": "failure", "url": URL + "/actions/runs/1"}, "settle": {"conclusion": "success", "url": "x"}}
    [p] = find_problems(world.store.live, at(DAY - ONE, "11:07"), runs)
    assert p.kind == "forecast-run" and "see the log" in p.text


def test_last_finished_run_skips_running_and_cancelled():
    runs = [{"conclusion": c, "url": c} for c in ("", "cancelled", "failure", "success")]
    assert health.last_finished_runs(lambda *a: json.dumps(runs))["settle"]["conclusion"] == "failure"
    assert health.last_finished_runs(lambda *a: "[]") == {}


def _bids(world, filled):  # noqa: F811
    with world.store.live:
        for i, f in enumerate(filled):
            for s in (NAIVE, LEAR_NAME):
                world.store.insert("bids", [{
                    "delivery_date": str(DAY + i * ONE), "strategy": s, "status": "live", "created_at": "a",
                    "gate_closure": "b", "code_version": "t", "filled_inputs": f, "soc_start_mwh": 1, "soc_end_mwh": 1,
                    "run_id": "r"}])


@pytest.mark.parametrize("filled, alert", [((None, "x", "x"), False), (("x", "x", "x"), True), (("x", "x"), False)])
def test_three_filled_forecasts_in_a_row(world, filled, alert):  # noqa: F811
    _bids(world, filled)
    assert ("stale-inputs" in states(world, DAY + (len(filled) - 2) * ONE, "13:00")) == alert


# -- performance ----------------------------------------------------------


def _results(world, days, lear, naive, lear_mae=7.0, naive_mae=10.0, start=0, status="live"):  # noqa: F811
    with world.store.live:
        for i in range(start, start + days):
            for s, st, p, m in ((LEAR_NAME, status, lear, lear_mae), (NAIVE, "live", naive, naive_mae), (BENCHMARK, "benchmark", 1000, None)):
                world.store.insert("daily_results", [{
                    "delivery_date": str(DAY + i * ONE), "strategy": s, "status": st, "revenue_eur": p, "degradation_eur": 0,
                    "profit_eur": p, "discharged_mwh": 1, "soc_start_mwh": 1, "soc_end_mwh": 1,
                    "mae_eur_per_mwh": m if st != "missed" else None, "settled_at": "x", "run_id": "r"}])


def test_performance_needs_a_full_window(world):  # noqa: F811
    assert performance(world.store.live)["share"] is None
    _results(world, 27, 500, 600)
    p = performance(world.store.live)
    assert not p["profit_alert"] and p["gain"] == pytest.approx(-100) and p["share"] == pytest.approx(0.5)
    _results(world, 1, 500, 600, start=27)
    assert performance(world.store.live)["profit_alert"]


def test_error_alert_and_missed_days_are_left_out(world):  # noqa: F811
    _results(world, 42, 700, 600, lear_mae=9.5)
    p = performance(world.store.live)
    assert p["error_alert"] and not p["profit_alert"]
    _results(world, 30, 0, 600, start=42, status="missed")
    assert performance(world.store.live) == p


def test_a_new_bad_window_replaces_an_old_good_one(world):  # noqa: F811
    _results(world, 60, 900, 600)
    _results(world, 28, 500, 600, start=60)
    assert performance(world.store.live)["gain"] == pytest.approx(-100)


# -- issues ---------------------------------------------------------------


def test_one_issue_from_due_to_missed_to_solved(world):  # noqa: F811
    github = FakeGitHub()

    def sync(day, clock):
        return sync_issues(find_problems(world.store.live, at(day, clock)), URL, "me", github)

    assert sync(DAY - ONE, "11:07") == ["opened forecast"]
    assert sync(DAY - ONE, "11:20") == []  # same problem: no second issue, no comment
    assert sync(DAY - ONE, "12:07") == ["updated forecast"]
    assert sync(DAY - ONE, "19:07") == []
    [issue] = github.issues.values()
    assert issue["open"] and issue["comments"] == 1 and "missed" in issue["title"]
    world.at(DAY + ONE, -1.5).job().forecast()
    assert sync(DAY, "10:40") == ["closed forecast"]
    assert not issue["open"] and len(github.issues) == 1


def test_unrelated_labelled_issue_is_left_alone():
    github = FakeGitHub()
    github.issues[1] = {"title": "t", "body": "written by hand", "open": True, "comments": 0}
    assert sync_issues([], URL, "me", github) == [] and github.issues[1]["open"]


def test_every_problem_links_to_an_existing_runbook_heading():
    source = (PROJECT_ROOT / "src/bessopt/live/health.py").read_text()
    headings = set(re.findall(r"^## (.+)$", (PROJECT_ROOT / "docs/runbook.md").read_text(), re.M))
    used = set(re.findall(r'"((?:A |No |Scoring |LEAR )[^"{]*)",?\n\s*\)\)', source)) | set(re.findall(r'", "([^"]+)",?\n\s*\)\)', source))
    assert len(used) == 6 and used <= headings


def test_command_needs_no_installed_packages(world, tmp_path):  # noqa: F811
    cmd = [sys.executable, "-S", "-m", "bessopt.live.health", "--db", str(tmp_path / "live.db")]
    r = subprocess.run(cmd, env={"PYTHONPATH": str(PROJECT_ROOT / "src")}, capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
