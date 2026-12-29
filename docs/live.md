# Live run: rules and decisions

Two jobs run every day for delivery day D = tomorrow (Stockholm time):

- `python -m bessopt.live forecast`, before gate closure (12:00): fetch data,
  forecast prices, optimize and store one schedule per strategy.
- `python -m bessopt.live settle`, after prices are published: record missed
  days, then score each stored schedule at the real prices.

The model, optimizer and settlement are the backtest's own functions.

## Rules

- A bid counts as live only if it is stored before gate closure. Runs stop
  storing five minutes early, to leave time to publish the result.
- Rows are only inserted, never changed. Rerunning a job does nothing.
- A day without a stored bid is recorded as missed: no trades, zero profit,
  state of charge unchanged. It cannot be filled in later.
- Each bid stores its creation time, code version and training period.
- Naive and LEAR are independent: one can be live while the other is missed.
- Perfect foresight is computed at settlement for every day, including missed
  ones, with its own state of charge.
- All strategies start with 10 MWh, as in the backtest.

## Method decisions

**LEAR runs without the wind forecast for D** (strategy `lear_no_wind_d0`,
decided 2026-12-22). EU Regulation 543/2013 requires the load forecast two
hours before gate closure (Art. 6), but the wind and solar forecast only by
18:00 on D-1 (Art. 14). On 2026-12-22 the wind forecast for the next day was
still missing on ENTSO-E at 10:56. The model still uses D-1's wind forecast.

The backtest in the README does use the wind forecast for D. Comparable
backtest numbers for the live model, same 650 days (2025-01-01 to 2026-10-12):

| LEAR | EUR/day | Share of perfect foresight |
|---|---:|---:|
| with wind for D (README) | 1,493 | 82.3 % |
| without wind for D (live) | 1,463 | 80.7 % |

The difference is −31 ± 7 EUR/day (one standard error).

**No wind forecast for D in the live model** (decided 2026-12-29). ECMWF's
weather forecast is out in time and was tested in place of ENTSO-E's. On 699
backtest days it was worth +16 ± 6 EUR/day, almost all of it in 2025
([README, Appendix A](../README.md#appendix-a-lear-forecaster-details)). The gain
is small, did not show in 2026, and would add a data source that can fail every
morning. Every run still logs in `input_checks` whether ENTSO-E's forecast is out
yet. If wind is ever added, it must be a *separate strategy* with its own start
date, so that each track record comes from a single model.

**Refitting.** The backtest refits every 7 days from 2025-01-01, always a
Wednesday. Live runs refit from scratch each day with training data ending the
day before the latest such Wednesday, which gives the same model.

**Missing inputs.** Until 10:30 LEAR waits for missing inputs. After that each
missing one is copied from the last complete day, at most 7 days back, and
named in `bids.filled_inputs`. The backtest already did this for load and
wind; for neighbouring prices it is new. Filled values are never used for
training. Cost on 322 backtest days (every second week, each day started at
1 MWh), when the input is one day older than it should be:

| Missing input | EUR/day | Change vs complete inputs |
|---|---:|---:|
| none | 1,471 | |
| DE-LU price, D-1 | 1,466 | −6 ± 10 |
| DK2 price, D-1 | 1,453 | −19 ± 11 |
| SE3 price, D-1 | 1,451 | −20 ± 7 |
| wind forecast, D-1 | 1,469 | −2 ± 8 |
| load forecast, D | 1,386 | −85 ± 20 |
| all of these | 1,334 | −137 ± 21 |
| *naive strategy, for comparison* | 1,214 | −257 ± 31 |

SE4's own prices for D-1 are not filled: both strategies depend on them, so
without them the day is missed. If a whole series cannot be downloaded, LEAR
fails for that run and naive still goes ahead.

## Monitoring

`watch.yml` checks the live run after every job and at [fixed times](#what-starts-the-runs). It
opens one GitHub issue per kind of problem and closes it when the problem is gone.
[runbook.md](runbook.md) says what to do in each case.

**Alert levels for the model** (chosen 2026-12-22 on the 650 backtest days of the
live model). Single days are too noisy: LEAR earned less than naive on 32 % of
them. Two rules on rolling windows of scored days, leaving out missed days:

- LEAR's profit over 28 days is below naive's, or
- LEAR's error over 42 days is above 0.9 times naive's.

To test them, a fault was put into the backtest at different start days:

| Rule | False alarms per year | Forecast one hour late | Two hours late | Week-old forecast | No better than naive |
|---|---:|---:|---:|---:|---:|
| profit, 28 days | 0 | 18 days | 7 days | 48 days (75 %) | 28 days (90 %) |
| error, 42 days | 0 | not found (42 %) | 32 days (90 %) | 18 days | 29 days |
| **either (used)** | **0** | **18 days** | **7 days** | **16 days** | **25 days** |
| share of perfect foresight < 65 %, 28 days | 1.7 | 19 days (95 %) | 7 days | 54 days (72 %) | 33 days (89 %) |

Each cell is the median number of days until the alarm; the percentage is how often
it went off within 90 days, if not always. The share of perfect foresight is shown
on the status page but raises no alarm: its normal range overlaps with naive's.

Limits: the levels were chosen on the same days they were tested on, and those hold
only about 15 separate 42-day windows. So "0 false alarms" means rare, not never.
The rules also need 28 and 42 scored days before they can go off.

## What starts the runs

GitHub's own schedule is too late for a noon deadline: on the first day its runs
started 5 to 7 hours after their time. An outside timer, cron-job.org, therefore
starts the same workflows through GitHub's API (Stockholm time):

| Job | Times |
|---|---|
| Forecast | 10:10, 10:40, 11:10, 11:40 |
| Scoring | 13:20, 15:20, 18:20 |
| Watch | 11:10, 12:10, 19:10 |

GitHub's schedule stays on as a fallback. Extra runs do no harm, because a stored
forecast is never changed. The timer's GitHub token can start, cancel and
disable workflows in this repository. It cannot change code or read secrets. cron-job.org sends an
email when it cannot start a run.

## Storage

Example queries are in [sql/](../sql/README.md).

- `live.db`, public, on the `live-data` branch: `runs`, `bids`, `forecasts`,
  `schedules`, `daily_results`, `input_checks`
  ([schema](../src/bessopt/live/schema.sql)). The GitHub Actions run linked in
  `runs.run_url` is independent evidence of when a forecast was made; commit
  dates alone are not, since they can be set freely.
- `prices.db`, private, in the Actions cache: day-ahead prices. They are not
  published, because it is not confirmed that ENTSO-E allows it. For the same
  reason the naive forecast, which is D-1's prices, is not stored in `live.db`.

## Status page

`site.yml` rebuilds one static page after every live run, also after a failed
one, and publishes it with GitHub Pages. It is built from `live.db` alone, so it
never sees market prices or the ENTSO-E key. The same job makes `card.svg`, the
image with the key figures in the README.
