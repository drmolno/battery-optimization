# Runbook: when the live run breaks

Problems arrive as GitHub issues with the label `live-alert`, assigned to the
repository owner. There is one open issue per kind of problem. It gets a comment
when the problem changes and closes by itself when it is gone. The
[status page](https://drmolno.github.io/battery-optimization/) shows the same.

All times are Stockholm time. Two rules for every case:

- **Rerunning a job is always safe.** What is stored is never changed.
- **Never edit `live.db` or fill in a missed day by hand.** That would end the
  honest track record.

Start a job by hand on the Actions page (*Live forecast* or *Live settle*, then
*Run workflow*), or with:

    gh workflow run live-forecast.yml -R drmolno/battery-optimization
    gh workflow run live-settle.yml -R drmolno/battery-optimization

## No forecast yet

**Issue:** "No forecast yet for …, deadline 11:55 today", from 11:00.

1. Start *Live forecast* now. It usually takes minutes, but over 20 if the data
   cache is gone.
2. If it ends as `waiting`, an input is not published yet: SE4's prices for today
   are missing. Start it again until 11:55.
3. If it fails, see [A run failed](#a-run-failed).
4. If no run started by itself this morning, see
   [Runs do not start](#runs-do-not-start).

## A forecast was missed

**Issue:** "Forecast missed for …", after 12:00.

Nothing can be done for that day: it counts as zero profit and the battery level
stays the same. Find out why, so that tomorrow works: open the morning's runs on
the Actions page. No runs at all means [Runs do not start](#runs-do-not-start).

## A run failed

**Issue:** "The latest forecast/settle run failed", with the error and a link.

| Error | Meaning | What to do |
|---|---|---|
| HTTP 599, 5xx, timeout | ENTSO-E is overloaded. Common. | Wait for the next slot, or start the job again |
| HTTP 401 | The API key is wrong or was withdrawn | Get a key from the ENTSO-E account page, then update the secret `ENTSOE_API_KEY` |
| `refused`, "too close to gate closure" | The run started after 11:55 | Nothing. Late runs must not store anything |
| "only … training days", "no feature row" | Data is missing or has changed format | Run the job locally with a scratch database (below) and look at the inputs |
| Failure before the job starts | Installing packages or the checkout failed | Read the log. Start the job again once |
| `git push` failed | The result was not published | Start the job again. If it was a forecast, do so before 11:55 |

To try a job locally without touching the live record:

    python -m bessopt.live forecast --db /tmp/try.db --prices-db /tmp/try-prices.db

## Scoring is behind

**Issue:** "Scoring is behind since …", from 19:00.

Nothing is lost: one successful *Live settle* scores all open days. Start it by
hand. If it ends as `noop`, ENTSO-E has not published the prices, so try again later.
One incomplete day also blocks the days after it, because perfect foresight needs
the battery level from the day before.

## LEAR keeps using old data

**Issue:** "LEAR has used old data 3 forecasts in a row".

The issue names the inputs. Check on the ENTSO-E website whether they are still
published. The forecasts remain valid but are somewhat worse;
[live.md](live.md#method-decisions) lists the cost per input. If a series has moved
or stopped for good, the model must change. Add that as a new strategy with its own
start date.

## LEAR is doing badly

**Issue:** "LEAR is doing worse than the backtest suggests".

The levels never went off in the 650 backtest days, so look for a fault first:

1. **Low profit, normal error:** suspect timing. Compare a forecast with the real
   prices hour by hour. A shift of one hour hardly changes the error but costs a
   lot of profit. Check the days after a clock change first.
2. **High error:** suspect the inputs. Look at `filled_inputs` and at whether a
   series has changed unit or resolution.
3. **No fault found:** the market has probably changed. Keep the strategy running
   and write it down. Do not tune it on the live days.

## Runs do not start

**How you notice:** no new runs on the Actions page. If the watcher does not start
either, there is no issue. The status page then says "No run since …" after 26 hours.

1. Start today's job by hand.
2. The runs are normally started by an [outside timer](live.md#what-starts-the-runs).
   Look at the job's history on [cron-job.org](https://console.cron-job.org/jobs):
   - **401:** the GitHub token has expired or is wrong. See
     [Replace the timer's token](#replace-the-timers-token).
   - **403 or 404:** the token lacks *Actions: write* or access to this repository.
   - **Disabled:** cron-job.org switches a job off after about 25 failures in a
     row. Fix the cause, then enable it again.
3. Check that *Live forecast*, *Live settle* and *Watch* are enabled on the Actions
   page. GitHub disables schedules in public repositories after 60 days without
   activity.
4. Look at [githubstatus.com](https://www.githubstatus.com). GitHub's own schedule
   is only a fallback: its runs can start many hours late, or not at all.

## Replace the timer's token

The token has an end date. When it passes, every timer job fails with 401 and
cron-job.org sends an email. To replace it, before or after that date:

1. On GitHub, open *Settings > Developer settings > Fine-grained tokens* and
   regenerate the token. It needs access to this repository only, with
   *Actions: Read and write*.
2. On cron-job.org, open each of the three jobs, go to *Advanced* and set the
   `Authorization` header to `Bearer `, one space, and the new token.
3. Press *Test run* in *Battery watch*. A 2xx answer means it works.
