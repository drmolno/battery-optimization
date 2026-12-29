"""Can ECMWF's weather forecast replace ENTSO-E's wind forecast, which is out too late?

Compares LEAR variants on the same days, refits and settlement:

    none          no wind forecast for D (the live model)
    entsoe        ENTSO-E's wind forecast for D (README backtest; published after gate closure)
    ecmwf_mapped  trained on ENTSO-E's forecasts of past days; for D, ECMWF wind converted to MW
    ecmwf         trained on ECMWF wind directly; needs a full training window of ECMWF data

ECMWF values are the forecasts made 48 hours before each hour, so they are
known well before gate closure on D-1. The archive starts in March 2024.
Weather data by Open-Meteo.com (CC BY 4.0), from ECMWF.

    python scripts/run_wind_source.py --start 2025-01-01 --end 2026-12-01
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

from bessopt.backtest import NaivePersistence, PerfectForesight, PointForecast, run_backtest
from bessopt.config import RESULTS_DIR, BatterySpec
from bessopt.data import entsoe
from bessopt.data.cache import cached_monthly
from bessopt.forecast import LEAR
from bessopt.forecast.evaluate import errors_by_day
from bessopt.forecast.features import build_dataset, daily_matrix
from bessopt.live.inputs import fill_from_last_day, is_complete

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FIELD = "wind_speed_100m_previous_day2"
# Spread over SE4: southern and north-eastern Skåne, Blekinge, Öland, Kronoberg, southern Halland.
POINTS = [(55.5, 13.4), (56.0, 14.0), (56.2, 15.2), (56.7, 16.6), (56.8, 14.6), (56.5, 13.0)]
FIRST = pd.Timestamp("2024-03-08")  # first full day in the archive
WINDOW, REFIT = 730, 7


def _fetch_wind(m0: pd.Timestamp, m1: pd.Timestamp) -> pd.DataFrame:
    a, b = m0.tz_convert("UTC"), m1.tz_convert("UTC")
    params = {
        "latitude": ",".join(str(p[0]) for p in POINTS),
        "longitude": ",".join(str(p[1]) for p in POINTS),
        "models": "ecmwf_ifs025",
        "hourly": FIELD,
        "wind_speed_unit": "ms",
        "timezone": "GMT",
        "start_date": max(a.date(), dt.date(2024, 3, 7)),
        "end_date": b.date(),
    }
    for attempt in range(4):
        try:
            r = requests.get(URL, params=params, timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    cols = {}
    for i, loc in enumerate(r.json()):
        cols[f"p{i}"] = pd.Series(loc["hourly"][FIELD], index=pd.to_datetime(loc["hourly"]["time"], utc=True), dtype=float)
    df = pd.DataFrame(cols)
    return df[(df.index >= a) & (df.index < b)]


def wind_index(end: pd.Timestamp) -> pd.Series:
    """Mean output (0-1) of a generic turbine over the points. The curve is not tuned."""
    v = cached_monthly("openmeteo", "ecmwf_wind100m_se4", FIRST, end, _fetch_wind)
    power = ((v**3 - 3**3) / (12**3 - 3**3)).clip(0, 1).where(v < 25, 0)
    return power.mean(axis=1).where(v.notna().all(axis=1))


def forecasts(start: dt.date, end: dt.date) -> dict[str, pd.DataFrame]:
    s, e = pd.Timestamp(start) - pd.Timedelta(days=WINDOW + 10), pd.Timestamp(end)
    prices = entsoe.day_ahead_prices(s, e)
    neighbours = {z: entsoe.day_ahead_prices(s, e, zone=entsoe.NEIGHBOURS[z]) for z in ("SE3", "DK2", "DE_LU")}
    for zone, p in neighbours.items():  # missing days in the test period: as in the live run
        for d in pd.date_range(start, e - pd.Timedelta(days=2)).date:
            if not is_complete(p, d):
                print(f"{zone} prices missing for {d}: copied from the last complete day")
                neighbours[zone] = p = fill_from_last_day(p, d)
    load = entsoe.load_forecast(s, e)
    wind = entsoe.wind_solar_forecast(s, e)["wind_onshore"]
    last = end - dt.timedelta(days=1)
    X0, Y = build_dataset(prices, neighbours, load, wind, wind_d0=False, last_day=last)
    X1, _ = build_dataset(prices, neighbours, load, wind, wind_d0=True, last_day=last)
    index = daily_matrix(wind_index(e), "1h")
    mw = X1.filter(like="wind_d0_")
    X2 = X0.join(index.add_prefix("ecmwf_d0_"), how="inner").dropna()

    Yk = Y.dropna()
    out: dict[str, list[pd.DataFrame]] = {k: [] for k in ("none", "entsoe", "ecmwf_mapped", "ecmwf")}
    days = pd.date_range(start, last)
    t0 = time.perf_counter()
    for i, d in enumerate(days):
        if i % REFIT == 0:
            def train(X, d=d):
                t = Yk.index[(Yk.index < d) & (Yk.index >= d - pd.Timedelta(days=WINDOW))].intersection(X.index)
                return LEAR().fit(X.loc[t], Yk.loc[t])

            m0, m1 = train(X0), train(X1)
            m2 = train(X2) if d - pd.Timedelta(days=WINDOW) >= FIRST else None
            # ECMWF index -> MW, one line for all hours, from the days before the refit.
            past = index.index[index.index < d].intersection(mw.index)
            x, y = index.loc[past].to_numpy().ravel(), mw.loc[past].to_numpy().ravel()
            ok = np.isfinite(x) & np.isfinite(y)
            slope, icept = np.polyfit(x[ok], y[ok], 1)
        out["none"].append(m0.predict(X0.loc[[d]]))
        out["entsoe"].append(m1.predict(X1.loc[[d]]))
        row = X1.loc[[d]].copy()
        row[mw.columns] = icept + slope * index.loc[[d]].to_numpy()
        out["ecmwf_mapped"].append(m1.predict(row))
        if m2 is not None:
            out["ecmwf"].append(m2.predict(X2.loc[[d]]))
        if (i + 1) % 140 == 0:
            print(f"  {d:%Y-%m-%d}  {i + 1}/{len(days)} days  {time.perf_counter() - t0:.0f} s", flush=True)
    return {k: pd.concat(v) for k, v in out.items() if v}


def _profit(args) -> pd.Series:
    name, table, prices, start, end = args
    spec = BatterySpec()
    if name == "perfect_foresight":
        strategy = PerfectForesight(spec)
    elif name == "naive":
        strategy = NaivePersistence(spec)
    else:
        strategy = PointForecast(table, name, spec)
    return run_backtest(strategy, prices, start, end, spec).daily["profit_eur"].rename(name)


def report(fc: dict[str, pd.DataFrame], start: dt.date, end: dt.date) -> pd.DataFrame:
    prices = entsoe.day_ahead_prices(pd.Timestamp(start) - pd.Timedelta(days=8), pd.Timestamp(end))
    jobs = [("perfect_foresight", None), ("naive", None), *fc.items()]
    with ProcessPoolExecutor(min(6, len(jobs))) as ex:
        d = pd.concat(list(ex.map(_profit, [(n, t, prices, start, end) for n, t in jobs])), axis=1)
    mae = errors_by_day(fc, prices, start, end).pivot(index="date", columns="model", values="mae")
    s = pd.DataFrame({"mae": mae.mean(), "eur_per_day": d.mean()})
    s["share_of_pf"] = 100 * s["eur_per_day"] / d["perfect_foresight"].mean()
    print(f"\n{start} to {end - dt.timedelta(days=1)}, {len(d)} days")
    print(s.reindex(d.columns).round(1).to_string())
    for a, b in [("entsoe", "none"), ("ecmwf_mapped", "none"), ("ecmwf_mapped", "entsoe"), ("ecmwf", "none")]:
        if a in d:
            p, m = d[a] - d[b], mae[a] - mae[b]
            weeks = p.groupby(np.arange(len(p)) // 7).mean()  # allows for correlation between days
            print(f"  {a} - {b}: {p.mean():+.1f} ± {weeks.std() / len(weeks) ** 0.5:.1f} EUR/day, "
                  f"MAE {m.mean():+.2f} ± {m.std() / len(m) ** 0.5:.2f}")
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2025, 1, 1))
    ap.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2026, 12, 1))
    args = ap.parse_args()
    fc = forecasts(args.start, args.end)
    direct = fc.pop("ecmwf", None)
    daily = report(fc, args.start, args.end)
    RESULTS_DIR.mkdir(exist_ok=True)
    daily.to_csv(RESULTS_DIR / "daily_wind_source.csv")
    if direct is not None and len(direct) < len(daily):
        report({**fc, "ecmwf": direct}, direct.index[0].date(), args.end)


if __name__ == "__main__":
    main()
