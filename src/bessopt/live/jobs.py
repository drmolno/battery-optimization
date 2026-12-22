"""The two daily jobs. See docs/live.md for the rules they implement."""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bessopt.backtest.runner import settle
from bessopt.backtest.strategies import NaivePersistence, PerfectForesight, PointForecast
from bessopt.config import MARKET_TZ, PROJECT_ROOT, BatterySpec
from bessopt.data.timegrid import day_bounds, gate_closure, native_resolution
from bessopt.forecast.features import build_dataset, slots_to_grid
from bessopt.forecast.lear import rolling_forecast
from bessopt.live import inputs as live_inputs
from bessopt.live.inputs import WINDOW_DAYS, Inputs, fill_from_last_day, is_complete, without_partial_day
from bessopt.live.store import Store, utc

NAIVE, LEAR_NAME = "naive", "lear_no_wind_d0"
STRATEGIES = (NAIVE, LEAR_NAME)
BENCHMARK = "perfect_foresight"

# First fit of the backtest. Refits follow every 7 days, so live runs continue
# its sequence (Wednesdays) without having to remember the last fit.
REFIT_ANCHOR = dt.date(2025, 1, 1)
# Stop storing a little early, so the result is also pushed before gate closure.
SAFETY_MARGIN = pd.Timedelta(minutes=5)
# From 10:30, LEAR inputs that are still missing are filled from the last
# complete day. Every input it uses is due by 10:00.
FILL_FROM = pd.Timedelta(minutes=90)


class Waiting(Exception):
    """An input is not published yet; a later run may succeed."""


class TooLate(Exception):
    """Gate closure has passed (or is too close)."""


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def refit_day(day: dt.date) -> dt.date:
    """Latest scheduled refit on or before ``day``. Training ends the day before."""
    return day - dt.timedelta(days=(day - REFIT_ANCHOR).days % 7)


def code_version() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    dirty = "-dirty" if git("status", "--porcelain", "--untracked-files=no").strip() else ""
    return git("rev-parse", "HEAD").strip() + dirty


def run_url() -> str | None:
    e = os.environ
    if "GITHUB_RUN_ID" not in e:
        return None
    return f"{e['GITHUB_SERVER_URL']}/{e['GITHUB_REPOSITORY']}/actions/runs/{e['GITHUB_RUN_ID']}"


def describe(ex: Exception) -> str:
    """Error text that is safe to publish: no API key, no URL."""
    text = re.sub(r"https?://\S+", "<url>", f"{type(ex).__name__}: {ex}")
    key = os.environ.get("ENTSOE_API_KEY", "").strip()
    return (text.replace(key, "<key>") if key else text)[:300]


@dataclass
class Job:
    store: Store
    spec: BatterySpec = BatterySpec()
    clock: Callable[[], pd.Timestamp] = now_utc
    fetch_inputs: Callable[[dt.date], Inputs] = live_inputs.fetch_inputs
    fetch_prices: Callable[[dt.date, dt.date], pd.Series] = live_inputs.fetch_prices
    input_available: Callable[[str, dt.date], bool] = live_inputs.input_available
    version: str = field(default_factory=code_version)
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def tomorrow(self) -> dt.date:
        return self.clock().tz_convert(MARKET_TZ).date() + dt.timedelta(days=1)

    # -- forecast ---------------------------------------------------------

    def forecast(self) -> str:
        """Forecast tomorrow and commit both schedules. Returns the run status."""
        started, day = self.clock(), self.tomorrow()
        todo = [s for s in STRATEGIES if self.store.bid(day, s) is None]
        outcome: dict[str, tuple[str, str]] = {}
        if todo:
            try:
                self._check_open(day)
                data = self.fetch_inputs(day)
            except Exception as ex:
                outcome = {s: self._outcome(ex) for s in todo}
            else:
                for s in todo:  # independent: one failing must not stop the other
                    try:
                        self._commit(day, s, data)
                        outcome[s] = ("ok", "stored")
                    except Exception as ex:
                        outcome[s] = self._outcome(ex)
        self._check_inputs(day)
        states = [state for state, _ in outcome.values()]
        status = next((x for x in ("failed", "refused", "waiting", "ok") if x in states), "noop")
        message = "; ".join(f"{s}: {m}" for s, (_, m) in outcome.items()) or "already stored"
        self._log("forecast", day, started, status, message)
        return status

    @staticmethod
    def _outcome(ex: Exception) -> tuple[str, str]:
        state = {Waiting: "waiting", TooLate: "refused"}.get(type(ex), "failed")
        return state, describe(ex)

    def _check_open(self, day: dt.date) -> None:
        if self.clock() >= gate_closure(day) - SAFETY_MARGIN:
            raise TooLate(f"too close to gate closure for {day}")

    def _commit(self, day: dt.date, strategy: str, data: Inputs) -> None:
        start, end = day_bounds(day)
        grid = pd.date_range(start, end, freq=native_resolution(day), inclusive="left")
        soc0 = self.store.soc_before(day, strategy, self.spec.soc_init)
        yesterday = day - dt.timedelta(days=1)
        if not is_complete(data.prices, yesterday):
            raise Waiting(f"SE4 prices for {yesterday} incomplete")

        meta = {"train_start": None, "train_cutoff": None, "filled_inputs": None}
        if strategy == NAIVE:
            model = NaivePersistence(self.spec)
            fc = None  # equals yesterday's prices, which we may not republish
        else:
            table, meta = self._lear(day, data)
            model = PointForecast(table, strategy, self.spec)
            fc = slots_to_grid(table.loc[pd.Timestamp(day)], grid)
        schedule = model.schedule(day, grid, soc0, data.prices[data.prices.index < start])
        # A zero price is enough here: only the state of charge is needed.
        _, stats = settle(schedule, pd.Series(0.0, index=grid), self.spec, soc0)

        key = {"strategy": strategy, "delivery_date": str(day)}
        with self.store.live:  # one transaction: all of it or nothing
            self._check_open(day)
            self.store.insert("bids", [{
                **key, "status": "live", "created_at": utc(self.clock()), "gate_closure": utc(gate_closure(day)),
                "code_version": self.version, **meta, "soc_start_mwh": soc0, "soc_end_mwh": stats["soc_end"],
                "run_id": self.run_id,
            }])
            if fc is not None:
                self.store.insert("forecasts", [
                    {**key, "period_start": utc(t), "price_eur_per_mwh": float(p)} for t, p in fc.items()
                ])
            self.store.insert("schedules", [
                {**key, "period_start": utc(t), "charge_mw": float(c), "discharge_mw": float(d)}
                for t, c, d in schedule[["charge_mw", "discharge_mw"]].itertuples()
            ])

    def _lear(self, day: dt.date, data: Inputs) -> tuple[pd.DataFrame, dict]:
        yesterday = day - dt.timedelta(days=1)
        for name, ex in data.errors.items():
            raise RuntimeError(f"download of {name} failed: {describe(ex)}")
        neighbours = dict(data.neighbours)
        load = without_partial_day(without_partial_day(data.load_fc, yesterday), day)
        wind = without_partial_day(data.wind_fc, yesterday)
        missing = [
            f"{name} {d}"
            for name, s, d in (
                ("load", load, day),
                ("load", load, yesterday),
                ("wind", wind, yesterday),
                *((f"{zone} price", s, yesterday) for zone, s in neighbours.items()),
            )
            if not is_complete(s, d)
        ]
        if missing and self.clock() < gate_closure(day) - FILL_FROM:
            raise Waiting("missing " + ", ".join(missing))
        # Load and wind are filled inside build_dataset, as in the backtest.
        for zone, s in neighbours.items():
            if not is_complete(s, yesterday):
                neighbours[zone] = fill_from_last_day(s, yesterday)

        X, Y = build_dataset(data.prices, neighbours, load, wind, wind_d0=False, last_day=day)
        D, refit = pd.Timestamp(day), pd.Timestamp(refit_day(day))
        if D not in X.index:
            raise ValueError(f"no feature row for {day}")
        table, _ = rolling_forecast(X, Y, refit, D + pd.Timedelta(days=1), WINDOW_DAYS, refit_every=7, verbose=False)
        # Same training days as inside rolling_forecast, for the record.
        first = X.index[X.index >= refit][0]
        train = Y.dropna().index.intersection(X.index)
        train = train[(train < first) & (train >= first - pd.Timedelta(days=WINDOW_DAYS))]
        if len(train) < 0.95 * WINDOW_DAYS:
            raise ValueError(f"only {len(train)} training days")
        if not np.isfinite(table.loc[D]).all():
            raise ValueError("forecast is not finite")
        return table, {
            "train_start": str(train.min().date()),
            "train_cutoff": str(train.max().date()),
            "filled_inputs": ", ".join(missing) or None,
        }

    def _check_inputs(self, day: dt.date) -> None:
        """Log when ENTSO-E's forecasts for ``day`` appear. Never fails a run."""
        for kind in ("load", "wind_solar"):
            if self.store.input_seen(day, kind):
                continue
            try:
                seen = self.input_available(kind, day)
            except Exception as ex:
                print(f"input check {kind}: {describe(ex)}")
                continue
            with self.store.live:
                self.store.insert("input_checks", [{
                    "delivery_date": str(day), "series": kind, "checked_at": utc(self.clock()), "available": int(seen),
                    "run_id": self.run_id,
                }])

    # -- settle -----------------------------------------------------------

    def settle(self) -> str:
        """Record missed days, then score every day whose prices are out."""
        started, last = self.clock(), self.tomorrow()
        try:
            missed = self._record_missed(last)
            settled = self._settle_open_days(last)
            status = "ok" if missed or settled else "noop"
            message = f"settled: {', '.join(settled) or 'none'}; missed: {', '.join(missed) or 'none'}"
        except Exception as ex:
            status, message = "failed", describe(ex)
        self._check_inputs(last)
        self._log("settle", last, started, status, message)
        return status

    def _days(self, last: dt.date) -> list[dt.date]:
        first = self.store.first_day()
        return [] if first is None else [d.date() for d in pd.date_range(first, last)]

    def _record_missed(self, last: dt.date) -> list[str]:
        out = []
        for day in self._days(last):
            if self.clock() < gate_closure(day):
                break
            for s in STRATEGIES:
                if self.store.bid(day, s) is None:
                    soc = self.store.soc_before(day, s, self.spec.soc_init)
                    with self.store.live:
                        self.store.insert("bids", [{
                            "strategy": s, "delivery_date": str(day), "status": "missed",
                            "created_at": utc(self.clock()), "gate_closure": utc(gate_closure(day)),
                            "code_version": self.version, "train_start": None, "train_cutoff": None,
                            "filled_inputs": None,
                            "soc_start_mwh": soc, "soc_end_mwh": soc, "run_id": self.run_id,
                        }])
                    out.append(f"{day} {s}")
        return out

    def _settle_open_days(self, last: dt.date) -> list[str]:
        open_days = [d for d in self._days(last) if self.store.result(d, BENCHMARK) is None]
        if not open_days:
            return []
        # One day earlier: the naive forecast is rebuilt from D-1's prices.
        first = open_days[0] - dt.timedelta(days=1)
        prices = self.fetch_prices(first, last + dt.timedelta(days=1))
        self.store.save_prices("SE4", prices)
        out = []
        for day in open_days:
            # Stop at a gap: perfect foresight needs the previous day's level.
            if not is_complete(prices, day) or any(self.store.bid(day, s) is None for s in STRATEGIES):
                break
            self._settle_day(day, prices)
            out.append(str(day))
        return out

    def _settle_day(self, day: dt.date, prices: pd.Series) -> None:
        start, end = day_bounds(day)
        actual = prices[(prices.index >= start) & (prices.index < end)]
        rows = [self._settle_bid(day, s, prices, actual) for s in STRATEGIES]

        previous = self.store.result(day - dt.timedelta(days=1), BENCHMARK)
        soc0 = self.spec.soc_init if previous is None else previous["soc_end_mwh"]
        best = PerfectForesight(self.spec).schedule(day, actual.index, soc0, prices, actual_prices=actual)
        rows.append(self._result(day, BENCHMARK, "benchmark", settle(best, actual, self.spec, soc0)[1], soc0, None))
        with self.store.live:
            self.store.insert("daily_results", rows)

    def _settle_bid(self, day: dt.date, strategy: str, prices: pd.Series, actual: pd.Series) -> dict:
        bid = self.store.bid(day, strategy)
        soc0 = bid["soc_start_mwh"]
        if bid["status"] == "missed":
            idle = dict(revenue_eur=0.0, degradation_eur=0.0, profit_eur=0.0, discharged_mwh=0.0, soc_end=soc0)
            return self._result(day, strategy, "missed", idle, soc0, None)
        schedule = self.store.series("schedules", day, strategy, ["charge_mw", "discharge_mw"])
        if not schedule.index.equals(actual.index):
            raise ValueError(f"{strategy} schedule and prices for {day} have different periods")
        _, stats = settle(schedule, actual, self.spec, soc0)
        if strategy == NAIVE:
            fc = NaivePersistence.forecast(day, actual.index, prices[prices.index < actual.index[0]])
        else:
            fc = self.store.series("forecasts", day, strategy, ["price_eur_per_mwh"])["price_eur_per_mwh"]
        mae = float(np.abs(fc.to_numpy() - actual.to_numpy()).mean())
        return self._result(day, strategy, "live", stats, soc0, mae)

    def _result(self, day, strategy, status, stats, soc0, mae) -> dict:
        return {
            "delivery_date": str(day), "strategy": strategy, "status": status,
            **{k: stats[k] for k in ("revenue_eur", "degradation_eur", "profit_eur", "discharged_mwh")},
            "soc_start_mwh": soc0, "soc_end_mwh": stats["soc_end"], "mae_eur_per_mwh": mae,
            "settled_at": utc(self.clock()), "run_id": self.run_id,
        }

    # -- log --------------------------------------------------------------

    def _log(self, job: str, day: dt.date, started: pd.Timestamp, status: str, message: str) -> None:
        with self.store.live:
            self.store.insert("runs", [{
                "run_id": self.run_id, "job": job, "delivery_date": str(day), "started_at": utc(started),
                "finished_at": utc(self.clock()), "status": status, "message": message,
                "code_version": self.version, "run_url": run_url(),
            }])
        print(f"{job} {day}: {status} ({message})")
