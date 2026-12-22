"""The queries in sql/, checked against the same numbers computed in pandas."""

import sqlite3

import numpy as np
import pandas as pd
import pytest
from test_health import _results
from test_live import DAY, ONE, world  # noqa: F401  (fixture)

from bessopt.config import MARKET_TZ, PROJECT_ROOT
from bessopt.data.timegrid import gate_closure
from bessopt.live.jobs import BENCHMARK, LEAR_NAME, NAIVE

SQL = sorted((PROJECT_ROOT / "sql").glob("*.sql"))


def run(con, name):
    [path] = [p for p in SQL if name in p.name]
    return pd.read_sql_query(path.read_text(), con)


@pytest.fixture
def con(world, tmp_path):  # noqa: F811
    """Three live days, then a missed one, all scored; prices for two zones."""
    for i in range(3):
        world.at(DAY + i * ONE, -1.5 + 0.25 * i).job().forecast()
        world.at(DAY + i * ONE, 1.5).job().settle()
    world.at(DAY + 3 * ONE, 1.5).job().settle()
    world.store.save_prices("SE3", world.truth * 10)  # must not leak into SE4 results
    con = sqlite3.connect(tmp_path / "live.db")
    con.execute("ATTACH ? AS private", (str(tmp_path / "prices.db"),))
    yield con
    con.close()


def merged(con, world, table):  # noqa: F811
    df = pd.read_sql_query(f"SELECT * FROM {table}", con)
    t = pd.to_datetime(df.period_start, utc=True).dt.tz_convert(MARKET_TZ)
    df["price"] = world.truth.reindex(pd.DatetimeIndex(t)).to_numpy()
    df["hour"] = t.dt.hour
    return df


def test_there_are_six_queries_and_all_return_rows(con):
    assert len(SQL) == 6
    assert all(len(run(con, p.name)) for p in SQL)


def test_track_record(con):
    out = run(con, "track_record").set_index("strategy")
    df = pd.read_sql_query("SELECT * FROM daily_results", con)
    profit = df.groupby("strategy").profit_eur.sum()
    assert list(out.loc[LEAR_NAME, ["days_run", "days_missed"]]) == [3, 1]
    assert list(out.loc[BENCHMARK, ["days_run", "days_missed"]]) == [4, 0]
    for s in (LEAR_NAME, NAIVE, BENCHMARK):
        assert out.loc[s, "eur_per_day"] == pytest.approx(profit[s] / 4, abs=0.51)
        assert out.loc[s, "pct_of_perfect_foresight"] == pytest.approx(100 * profit[s] / profit[BENCHMARK], abs=0.051)
    assert out.loc[NAIVE, "mean_abs_error"] == pytest.approx(df[df.strategy == NAIVE].mae_eur_per_mwh.mean(), abs=0.051)


def test_rolling_profit_uses_28_days_and_skips_missed_ones(world, tmp_path):  # noqa: F811
    _results(world, 10, 700, 600)
    _results(world, 5, 0, 600, start=10, status="missed")
    _results(world, 28, 500, 600, start=15)
    with sqlite3.connect(tmp_path / "live.db") as con:
        out = run(con, "rolling_profit")
    assert len(out) == 38 and out.days_in_window.max() == 28
    assert out.gain_28_days.iloc[9] == 100 and out.gain_28_days.iloc[-1] == -100
    assert out.gain_28_days.iloc[-2] == round((27 * -100 + 100) / 28)


def test_operations(con):
    out = run(con, "operations")
    assert len(out) == 8  # four days, two strategies, however many runs a day had
    live = out[out.status == "live"]
    assert sorted(live.minutes_before_gate.unique()) == [60, 75, 90]
    assert out[out.status == "missed"].minutes_before_gate.isna().all()
    assert set(live.runs) == {1} and set(out[out.status == "missed"].runs) == {0}


def test_operations_counts_a_failed_attempt_once(world, tmp_path):  # noqa: F811
    good = world.inputs
    world.inputs = lambda day: 1 / 0
    world.at(DAY, -3).job().forecast()
    world.inputs = good
    world.at(DAY, -2).job().forecast()
    with sqlite3.connect(tmp_path / "live.db") as con:
        out = run(con, "operations")
    assert len(out) == 2 and set(out.runs) == {2} and set(out.failed_runs) == {1}


def test_input_timing_ignores_checks_after_gate_closure(world, tmp_path):  # noqa: F811
    # Wind is published after the auction on the first day, before it on the second.
    seen = {"now": False}
    kw = {"input_available": lambda kind, day: kind == "load" or seen["now"]}
    world.at(DAY, -1).job(**kw).forecast()
    seen["now"] = True
    world.at(DAY, 1.5).job(**kw).settle()
    world.at(DAY + ONE, -1).job(**kw).forecast()
    with sqlite3.connect(tmp_path / "live.db") as con:
        out = run(con, "input_timing").set_index("series")
    assert list(out.loc["load"]) == [2, 2, 100] and list(out.loc["wind_solar"]) == [2, 1, 50]


def test_error_by_hour(con, world):  # noqa: F811
    out = run(con, "error_by_hour").set_index("hour")
    df = merged(con, world, "forecasts")
    err = df.price_eur_per_mwh - df.price
    assert list(out.index) == list(range(24)) and set(out.days) == {3}
    assert np.allclose(out.mean_abs_error, err.abs().groupby(df.hour).mean(), atol=0.051)
    assert np.allclose(out.mean_error, err.groupby(df.hour).mean(), atol=0.051)


def test_buy_sell_prices(con, world):  # noqa: F811
    out = run(con, "buy_sell_prices").set_index("strategy")
    df = merged(con, world, "schedules")
    for s, g in df.groupby("strategy"):
        assert out.loc[s, "sold_mwh"] == pytest.approx(g.discharge_mw.sum() / 4, abs=0.051)
        assert out.loc[s, "avg_buy_price"] == pytest.approx(np.average(g.price, weights=g.charge_mw), abs=0.051)
        assert out.loc[s, "avg_sell_price"] == pytest.approx(np.average(g.price, weights=g.discharge_mw), abs=0.051)


def test_gate_and_storage_time_share_a_utc_day():
    """Query 03 subtracts clock times only, which needs both on one UTC day."""
    assert all(gate_closure(d.date()).tz_convert("UTC").hour in (10, 11) for d in pd.date_range("2026-01-01", "2026-12-31"))
