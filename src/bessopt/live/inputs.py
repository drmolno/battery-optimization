"""Live inputs from ENTSO-E, limited to the history the model needs."""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pandas as pd

from bessopt.backtest.strategies import NaivePersistence
from bessopt.data.timegrid import day_bounds, infer_resolution

WINDOW_DAYS = 730
# Training window + 7-day price lag + up to 6 days since the last refit.
HISTORY_DAYS = WINDOW_DAYS + 7 + 6
MODEL_NEIGHBOURS = ("SE3", "DK2", "DE_LU")


@dataclass
class Inputs:
    prices: pd.Series
    neighbours: dict[str, pd.Series]
    load_fc: pd.Series
    wind_fc: pd.Series
    # Series that could not be downloaded; they are left empty above.
    errors: dict[str, Exception] = field(default_factory=dict)


def is_complete(series: pd.Series, day: dt.date) -> bool:
    """Whether ``series`` has a value for every period of ``day``."""
    start, end = day_bounds(day)
    s = series.dropna()
    s = s[(s.index >= start) & (s.index < end)]
    if len(s) < 2:
        return False
    grid = pd.date_range(start, end, freq=infer_resolution(s.index), inclusive="left")
    return grid.isin(s.index).all()


def without_partial_day(series: pd.Series, day: dt.date) -> pd.Series:
    """Drop ``day`` if incomplete, so that it is imputed and flagged as a whole.

    ``daily_matrix`` would otherwise stretch the last value over the gap.
    """
    if is_complete(series, day):
        return series
    start, end = day_bounds(day)
    return series[(series.index < start) | (series.index >= end)]


def fill_from_last_day(series: pd.Series, day: dt.date, max_age: int = 7) -> pd.Series:
    """Replace ``day`` by the last complete day before it, matched by clock time."""
    start, end = day_bounds(day)
    grid = pd.date_range(start, end, freq="15min", inclusive="left")
    for age in range(1, max_age + 1):
        source = day - dt.timedelta(days=age)
        if is_complete(series, source):
            filled = NaivePersistence.forecast(source + dt.timedelta(days=1), grid, series)
            rest = series[(series.index < start) | (series.index >= end)]
            return pd.concat([rest, filled]).sort_index()
    raise ValueError(f"no complete day in the {max_age} days before {day}")


def _retry(fn: Callable, attempts: int = 3, wait_s: float = 5.0):
    from entsoe.exceptions import NoMatchingDataError

    for k in range(attempts):
        try:
            return fn()
        except NoMatchingDataError:  # not published: asking again won't help
            raise
        except Exception:
            if k == attempts - 1:
                raise
            time.sleep(wait_s)


def fetch_inputs(day: dt.date) -> Inputs:
    """Everything the forecast for ``day`` may use; one thread per series.

    Only SE4 prices are essential. If another series fails, the error is kept
    for LEAR to report, so that the naive strategy can still run.
    """
    from bessopt.data import entsoe

    start = day - dt.timedelta(days=HISTORY_DAYS)
    zones = {"SE4": entsoe.ENTSOE_ZONE} | {z: entsoe.NEIGHBOURS[z] for z in MODEL_NEIGHBOURS}
    jobs: dict[str, Callable] = {
        z: (lambda code=code: entsoe.day_ahead_prices(start, day, zone=code)) for z, code in zones.items()
    }
    jobs["load"] = lambda: _load_forecast(start, day)
    jobs["wind"] = lambda: entsoe.wind_solar_forecast(start, day)["wind_onshore"]
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = {name: pool.submit(_retry, fn) for name, fn in jobs.items()}
    errors = {name: f.exception() for name, f in futures.items() if f.exception()}
    if "SE4" in errors:
        raise errors["SE4"]
    got = {name: pd.Series(dtype=float) if name in errors else f.result() for name, f in futures.items()}
    return Inputs(got["SE4"], {z: got[z] for z in MODEL_NEIGHBOURS}, got["load"], got["wind"], errors)


def _load_forecast(start: dt.date, day: dt.date) -> pd.Series:
    from entsoe.exceptions import NoMatchingDataError

    from bessopt.data import entsoe

    try:
        return entsoe.load_forecast(start, day + dt.timedelta(days=1))
    except NoMatchingDataError:
        # On the last day of a month, ``day`` is alone in its month's query.
        return entsoe.load_forecast(start, day)


def fetch_prices(start: dt.date, end: dt.date) -> pd.Series:
    """SE4 prices for delivery days in [start, end), as far as published."""
    from entsoe.exceptions import NoMatchingDataError

    from bessopt.data import entsoe

    try:
        return _retry(lambda: entsoe.day_ahead_prices(start, end))
    except NoMatchingDataError:
        # The last month in the range has no published prices yet.
        first = end.replace(day=1) if end.day > 1 else (end - dt.timedelta(days=1)).replace(day=1)
        if first <= start:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="Europe/Stockholm"), name="price")
        return _retry(lambda: entsoe.day_ahead_prices(start, first))


def input_available(kind: str, day: dt.date) -> bool:
    from bessopt.data import entsoe

    return entsoe.has_forecast(kind, *day_bounds(day))
