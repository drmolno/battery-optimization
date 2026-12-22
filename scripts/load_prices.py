"""Download SE4 prices for the days in a live database, for queries 05 and 06.

The live run does not publish prices, so everyone fetches their own copy with
their own ENTSO-E key:

    python scripts/load_prices.py --db live.db --prices-db prices.db
"""

import argparse
import datetime as dt
from pathlib import Path

from bessopt.live.inputs import fetch_prices
from bessopt.live.store import Store

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--prices-db", type=Path, default=Path("prices.db"))
    args = ap.parse_args()
    if not args.db.exists():
        raise SystemExit(f"{args.db} does not exist")
    store = Store(args.db, args.prices_db)
    first = store.first_day()
    if first is None:
        raise SystemExit("no forecasts yet")
    last = dt.date.fromisoformat(store.live.execute("SELECT MAX(delivery_date) FROM bids").fetchone()[0])
    prices = fetch_prices(first, last + dt.timedelta(days=1))
    store.save_prices("SE4", prices)
    store.close()
    print(f"{len(prices)} prices for {first} to {last} in {args.prices_db}")
