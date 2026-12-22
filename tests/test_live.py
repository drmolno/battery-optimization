"""Live jobs: late runs, reruns, missing inputs, missed days, clock changes."""

import datetime as dt
from functools import partial

import numpy as np
import pandas as pd
import pytest

from bessopt.config import MARKET_TZ
from bessopt.data.timegrid import day_bounds, gate_closure
from bessopt.forecast.features import build_dataset, daily_matrix
from bessopt.forecast.lear import rolling_forecast
from bessopt.live import jobs
from bessopt.live.inputs import Inputs, fill_from_last_day, is_complete
from bessopt.live.jobs import BENCHMARK, LEAR_NAME, NAIVE, Job, refit_day
from bessopt.live.store import Store

DAY = dt.date(2026, 11, 18)
ONE = dt.timedelta(days=1)


class Climatology:
    """Fast stand-in for LEAR: the mean price of each slot."""

    def fit(self, X, Y):
        self.mean = Y.mean()
        return self

    def predict(self, X):
        return pd.DataFrame([self.mean] * len(X), index=X.index)

    def coefficients(self, all_columns=None):
        return pd.DataFrame({"c": [0.0]})


def _series(start: dt.date, end: dt.date, freq: str, scale: float = 1.0, seed: int = 0) -> pd.Series:
    idx = pd.date_range(day_bounds(start)[0], day_bounds(end)[0], freq=freq, inclusive="left")
    hour = idx.hour + idx.minute / 60
    noise = np.random.default_rng(seed).normal(0, 5, len(idx))
    return pd.Series(scale * (60 + 40 * np.sin(2 * np.pi * (hour - 8) / 24) + noise), index=idx)


def _cut(s: pd.Series, day: dt.date, keep: int = 0) -> pd.Series:
    """Remove ``day`` from a series, except its first ``keep`` values."""
    a, b = day_bounds(day)
    inside = s[(s.index >= a) & (s.index < b)]
    return s.drop(inside.index[keep:])


class World:
    """A fake clock and a fake ENTSO-E around one database."""

    def __init__(self, tmp_path, day=DAY):
        self.store = Store(tmp_path / "live.db", tmp_path / "prices.db")
        self.now = gate_closure(day) - pd.Timedelta(hours=2)
        self.truth = _series(day - dt.timedelta(days=80), day + dt.timedelta(days=6), "15min")
        self.edit = lambda inputs: inputs
        self.fetches = 0

    def inputs(self, day):
        self.fetches += 1
        a = day - dt.timedelta(days=80)
        known = self.truth[self.truth.index < day_bounds(day)[0]]
        nb = {z: _series(a, day, "h", seed=i) for i, z in enumerate(("SE3", "DK2", "DE_LU"), 1)}
        return self.edit(Inputs(known, nb, _series(a, day + ONE, "h", 40, 4), _series(a, day, "h", 10, 5)))

    def published(self, start, end):
        """Prices up to the last day whose auction has cleared."""
        out = self.truth[(self.truth.index >= day_bounds(start)[0]) & (self.truth.index < day_bounds(end)[0])]
        ok = [self.now >= gate_closure(d) + pd.Timedelta(hours=1) for d in out.index.date]
        return out[ok]

    def job(self, **kw):
        kw = {"clock": lambda: self.now, "input_available": lambda kind, day: kind == "load"} | kw
        return Job(self.store, fetch_inputs=self.inputs, fetch_prices=self.published, version="test", **kw)

    def at(self, day, hours):
        """Move the clock to ``hours`` relative to gate closure for ``day``."""
        self.now = gate_closure(day) + pd.Timedelta(hours=hours)
        return self

    def rows(self, table):
        return [tuple(r) for r in self.store.live.execute(f"SELECT * FROM {table} ORDER BY 1, 2")]


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "WINDOW_DAYS", 60)
    monkeypatch.setattr(jobs, "rolling_forecast", partial(rolling_forecast, model_factory=Climatology))
    w = World(tmp_path)
    yield w
    w.store.close()


DECISIONS = ("bids", "forecasts", "schedules")


def test_forecast_is_stored_before_gate_closure_with_its_provenance(world):
    assert world.job().forecast() == "ok"
    bid = world.store.bid(DAY, LEAR_NAME)
    assert bid["status"] == "live" and bid["created_at"] < bid["gate_closure"]
    assert bid["train_cutoff"] == str(refit_day(DAY) - ONE)
    assert bid["code_version"] == "test" and bid["filled_inputs"] is None
    assert len(world.rows("forecasts")) == 96
    assert len(world.rows("schedules")) == 2 * 96
    # The naive forecast is yesterday's prices, which must not be published.
    assert {r[0] for r in world.rows("forecasts")} == {LEAR_NAME}


@pytest.mark.parametrize("hours", [-0.05, 0, 3])
def test_late_run_is_refused(world, hours):
    assert world.at(DAY, hours).job().forecast() == "refused"
    assert world.fetches == 0
    assert all(world.rows(t) == [] for t in DECISIONS)


def test_run_that_finishes_too_late_stores_nothing(world):
    ticks = iter([-1.0, -1.0, -1.0])  # in time at the start, late when storing

    def clock():
        return gate_closure(DAY) + pd.Timedelta(hours=next(ticks, 0.1))

    # The day is fixed at the start, so passing noon cannot shift it.
    assert world.job(clock=clock).forecast() == "refused"
    assert all(world.rows(t) == [] for t in DECISIONS)


def test_database_itself_rejects_a_late_live_bid(world):
    world.job().forecast()
    late = dict(world.store.bid(DAY, NAIVE)) | {"strategy": "x", "created_at": "2026-11-17T11:00:00Z"}
    with pytest.raises(Exception, match="CHECK"), world.store.live:
        world.store.insert("bids", [late])


def test_forecast_rerun_changes_nothing(world):
    world.job().forecast()
    before = [world.rows(t) for t in DECISIONS]
    world.truth = world.truth + 100  # even if the inputs were revised
    world.now += pd.Timedelta(minutes=30)
    assert world.job().forecast() == "noop"
    assert world.fetches == 1
    assert [world.rows(t) for t in DECISIONS] == before
    assert world.at(DAY, 1).job().forecast() == "noop"  # late, but nothing left to do


@pytest.mark.parametrize("keep", [0, 1])
def test_missing_or_partial_load_waits_then_is_filled(world, keep):
    def edit(i):
        i.load_fc = _cut(i.load_fc, DAY, keep)
        return i

    world.edit = edit
    assert world.job().forecast() == "waiting"
    assert world.store.bid(DAY, NAIVE) is not None  # naive does not need it
    assert world.store.bid(DAY, LEAR_NAME) is None
    assert world.at(DAY, -0.7).job().forecast() == "ok"
    assert world.store.bid(DAY, LEAR_NAME)["filled_inputs"] == f"load {DAY}"


@pytest.mark.parametrize("keep", [0, 5])
def test_missing_neighbour_price_waits_then_is_filled(world, monkeypatch, keep):
    seen = {}

    def spy(prices, neighbours, *args, **kw):
        seen.update(neighbours)
        return build_dataset(prices, neighbours, *args, **kw)

    def edit(i):
        i.neighbours["DE_LU"] = _cut(i.neighbours["DE_LU"], DAY - ONE, keep)
        return i

    monkeypatch.setattr(jobs, "build_dataset", spy)
    world.edit = edit
    assert world.job().forecast() == "waiting"
    assert world.store.bid(DAY, NAIVE) is not None  # naive does not need it
    assert world.store.bid(DAY, LEAR_NAME) is None
    assert world.at(DAY, -0.7).job().forecast() == "ok"
    assert world.store.bid(DAY, LEAR_NAME)["filled_inputs"] == f"DE_LU price {DAY - ONE}"
    by_day = daily_matrix(seen["DE_LU"], "1h")
    np.testing.assert_allclose(by_day.loc[str(DAY - ONE)], by_day.loc[str(DAY - 2 * ONE)])


def test_fill_uses_the_last_complete_day_and_handles_clock_changes():
    sunday = dt.date(2026, 10, 25)  # 25 hours
    s = _series(sunday - 5 * ONE, sunday + ONE, "h")
    gap = _cut(_cut(s, sunday), sunday - ONE, keep=3)
    filled = fill_from_last_day(gap, sunday)
    assert is_complete(filled, sunday)
    by_day = daily_matrix(filled, "1h")
    np.testing.assert_allclose(by_day.loc[str(sunday)], by_day.loc[str(sunday - 2 * ONE)])
    with pytest.raises(ValueError, match="no complete day"):
        fill_from_last_day(gap, sunday, max_age=1)


def test_missing_own_prices_are_not_filled(world):
    def edit(i):
        i.prices = _cut(i.prices, DAY - ONE)
        return i

    world.edit = edit
    assert world.at(DAY, -0.7).job().forecast() == "waiting"
    assert all(world.rows(t) == [] for t in DECISIONS)


def test_failed_download_stops_lear_only(world):
    def edit(i):
        i.neighbours["DK2"], i.errors = pd.Series(dtype=float), {"DK2": ConnectionError("down")}
        return i

    world.edit = edit
    assert world.at(DAY, -0.7).job().forecast() == "failed"
    assert world.store.bid(DAY, NAIVE) is not None
    assert world.store.bid(DAY, LEAR_NAME) is None


def test_model_crash_does_not_stop_naive(world, monkeypatch):
    monkeypatch.setenv("ENTSOE_API_KEY", "sekret")

    def crash(*a, **k):
        raise RuntimeError("sekret at https://example.org/api?securityToken=sekret")

    monkeypatch.setattr(jobs, "rolling_forecast", crash)
    assert world.job().forecast() == "failed"
    assert world.store.bid(DAY, NAIVE) is not None
    message = world.store.live.execute("SELECT message FROM runs").fetchone()[0]
    assert "RuntimeError" in message and "sekret" not in message and "http" not in message


def test_settle_waits_for_prices_then_scores_once(world):
    world.job().forecast()
    assert world.job().settle() == "noop"
    assert world.at(DAY, 1.5).job().settle() == "ok"
    res = {s: world.store.result(DAY, s) for s in (NAIVE, LEAR_NAME, BENCHMARK)}
    assert res[BENCHMARK]["profit_eur"] >= max(res[NAIVE]["profit_eur"], res[LEAR_NAME]["profit_eur"])
    assert res[LEAR_NAME]["soc_end_mwh"] == pytest.approx(world.store.bid(DAY, LEAR_NAME)["soc_end_mwh"])
    a, b = day_bounds(DAY)
    actual = world.truth[(world.truth.index >= a) & (world.truth.index < b)]
    lagged = world.truth[(world.truth.index >= day_bounds(DAY - ONE)[0]) & (world.truth.index < a)]
    assert res[NAIVE]["mae_eur_per_mwh"] == pytest.approx(np.abs(actual.to_numpy() - lagged.to_numpy()).mean())

    before = world.rows("daily_results")
    assert world.job().settle() == "noop"
    assert world.rows("daily_results") == before


def test_missed_day_trades_nothing_and_keeps_state_of_charge(world):
    world.job().forecast()
    # No forecast run for DAY + 1; settlement notices once its gate has closed.
    assert world.at(DAY + ONE, 1.5).job().settle() == "ok"
    for s in (NAIVE, LEAR_NAME):
        end = world.store.bid(DAY, s)["soc_end_mwh"]
        bid, res = world.store.bid(DAY + ONE, s), world.store.result(DAY + ONE, s)
        assert bid["status"] == res["status"] == "missed"
        assert res["profit_eur"] == 0 and res["mae_eur_per_mwh"] is None
        assert bid["soc_start_mwh"] == bid["soc_end_mwh"] == res["soc_end_mwh"] == end
    # A missed day cannot be filled in afterwards ...
    assert world.at(DAY + ONE, 2).job().forecast() == "noop"
    # ... and the next day starts from the unchanged level.
    assert world.at(DAY + 2 * ONE, -2).job().forecast() == "ok"
    assert world.store.bid(DAY + 2 * ONE, NAIVE)["soc_start_mwh"] == world.store.bid(DAY, NAIVE)["soc_end_mwh"]


@pytest.mark.parametrize("day, periods", [(dt.date(2026, 3, 29), 92), (dt.date(2026, 10, 25), 100)])
def test_clock_change_days(tmp_path, world, day, periods):
    w = World(tmp_path / "dst", day)
    assert w.job().forecast() == "ok"
    assert w.at(day, 1.5).job().settle() == "ok"
    assert len(w.rows("forecasts")) == periods
    assert len(w.rows("schedules")) == 2 * periods
    assert w.store.result(day, BENCHMARK)["profit_eur"] >= w.store.result(day, LEAR_NAME)["profit_eur"]
    # The day after, D-1 is the short or long day.
    assert w.at(day + ONE, -2).job().forecast() == "ok"
    w.store.close()


def test_refit_rule_reproduces_the_backtest_sequence():
    refits = [d.date() for d in pd.date_range("2025-01-01", "2026-10-12", freq="7D")]
    days = [d.date() for d in pd.date_range("2025-01-01", "2026-10-12")]
    assert sorted({refit_day(d) for d in days}) == refits
    assert refit_day(dt.date(2026, 12, 23)) == dt.date(2026, 12, 23)
    assert refit_day(dt.date(2026, 12, 22)) == dt.date(2026, 12, 16)


def test_input_arrival_is_logged_until_seen(world):
    world.job().forecast()
    world.now += pd.Timedelta(minutes=30)
    world.job().forecast()
    checks = [(r[1], r[3]) for r in world.rows("input_checks")]
    assert checks.count(("load", 1)) == 1  # seen once, not asked again
    assert checks.count(("wind_solar", 0)) == 2


def test_without_wind_d0_the_forecast_day_needs_no_wind(world):
    i = world.inputs(DAY)
    X, _ = build_dataset(i.prices, i.neighbours, i.load_fc, i.wind_fc, wind_d0=False)
    assert X.index.max() == pd.Timestamp(DAY)
    assert not any(c.startswith("wind_d0_") for c in X) and X["exog_imputed"].iloc[-1] == 0
    X, _ = build_dataset(i.prices, i.neighbours, i.load_fc, i.wind_fc)
    assert X.index.max() == pd.Timestamp(DAY - ONE)  # the default still needs it


def test_is_complete():
    s = _series(DAY, DAY + ONE, "15min")
    assert is_complete(s, DAY) and not is_complete(s, DAY + ONE)
    assert not is_complete(s.drop(s.index[40]), DAY)
    assert str(s.index.tz) == MARKET_TZ
