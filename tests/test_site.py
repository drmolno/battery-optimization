"""The public page: built from live.db with the standard library only."""

import json
import re
import subprocess
import sys
from xml.etree import ElementTree

import pytest
from test_live import DAY, ONE, world  # noqa: F401  (fixture)

from bessopt.config import PROJECT_ROOT
from bessopt.live import site
from bessopt.live.jobs import BENCHMARK, LEAR_NAME, NAIVE


def _data(html: str) -> dict:
    return json.loads(re.search(r"^const DATA = (.*);$", html, re.M).group(1))


def test_page_shows_live_and_missed_days(world):  # noqa: F811
    world.job().forecast()
    world.at(DAY + ONE, 1.5).job().settle()  # nobody forecast DAY + 1
    data = _data(site.render(site.collect(world.store.live)))
    assert {(r["delivery_date"], r["strategy"], r["status"]) for r in data["results"]} == {
        (str(DAY), NAIVE, "live"), (str(DAY), LEAR_NAME, "live"), (str(DAY), BENCHMARK, "benchmark"),
        (str(DAY + ONE), NAIVE, "missed"), (str(DAY + ONE), LEAR_NAME, "missed"), (str(DAY + ONE), BENCHMARK, "benchmark"),
    }
    detail = data["details"][str(DAY)]
    assert detail["times"][0] == "00:00" and detail["times"][-1] == "23:45"
    assert len(detail["times"]) == len(detail["forecast"]) == len(detail["power"][NAIVE]) == 96


def test_page_builds_from_an_empty_database(world):  # noqa: F811
    data = _data(site.render(site.collect(world.store.live)))
    assert data["bids"] == data["results"] == data["runs"] == [] and data["details"] == {}


def test_stored_text_cannot_break_out_of_the_script(world):  # noqa: F811
    data = site.collect(world.store.live) | {"runs": [{"message": "</script><script>alert(1)</script>"}]}
    html = site.render(data)
    assert html.count("</script>") == 1 and _data(html)["runs"] == data["runs"]


def test_card_counts_missed_days_as_zero_profit(world):  # noqa: F811
    assert "no day scored yet" in site.card(site.collect(world.store.live))
    world.job().forecast()
    assert ">1</text>" in site.card(site.collect(world.store.live))  # stored, not yet scored
    world.at(DAY + ONE, 1.5).job().settle()  # nobody forecast DAY + 1
    svg = site.card(site.collect(world.store.live))
    [profit] = world.store.live.execute("SELECT SUM(profit_eur) / 2 FROM daily_results WHERE strategy = ?", (LEAR_NAME,)).fetchone()
    assert ">1</text>" in svg and ">1 missed<" in svg and f">{profit:,.0f}<" in svg
    ElementTree.fromstring(svg)


@pytest.mark.parametrize("exists, code", [(True, 0), (False, 1)])
def test_command_needs_no_installed_packages(world, tmp_path, exists, code):  # noqa: F811
    db = tmp_path / ("live.db" if exists else "nothing.db")
    out = tmp_path / "site"
    cmd = [sys.executable, "-S", "-m", "bessopt.live.site", "--db", str(db), "--out", str(out)]
    r = subprocess.run(cmd, env={"PYTHONPATH": str(PROJECT_ROOT / "src")}, capture_output=True, cwd=tmp_path)
    assert r.returncode == code
    assert (out / "index.html").exists() == exists
