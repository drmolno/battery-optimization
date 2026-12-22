# Analysis queries

Six queries on the live results. The tables are described in
[schema.sql](../src/bessopt/live/schema.sql).

| Query | Question |
|---|---|
| [01_track_record](01_track_record.sql) | How has each strategy done since the start? |
| [02_rolling_profit](02_rolling_profit.sql) | Does LEAR keep beating naive? |
| [03_operations](03_operations.sql) | How close to the deadline was each forecast, and how many attempts did it take? |
| [04_input_timing](04_input_timing.sql) | Are the load and wind forecasts published before the auction closes? |
| [05_error_by_hour](05_error_by_hour.sql) | At which hours is LEAR wrong, and in which direction? |
| [06_buy_sell_prices](06_buy_sell_prices.sql) | At what average prices does each strategy buy and sell? |

Get the latest database and run a query:

```bash
curl -fsSLO https://drmolno.github.io/battery-optimization/live.db
sqlite3 -box live.db < sql/01_track_record.sql
```

Queries 05 and 06 also need market prices. These are not published here, because
it is not confirmed that ENTSO-E allows it. With your own ENTSO-E key in `.env`:

```bash
python scripts/load_prices.py --db live.db --prices-db prices.db
sqlite3 -box -cmd "ATTACH 'prices.db' AS private" live.db < sql/05_error_by_hour.sql
```

The SQL avoids SQLite-only functions so that it should also run on Postgres. It
has only been tested on SQLite.
