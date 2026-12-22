"""SQLite storage for live runs: insert-only, so nothing can be rewritten."""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import pandas as pd

from bessopt.config import MARKET_TZ

SQL_DIR = Path(__file__).parent


def utc(t: pd.Timestamp) -> str:
    return t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _open(path: Path, schema: str) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript((SQL_DIR / schema).read_text())
    return con


class Store:
    """Public results (``live.db``) and private prices (``prices.db``)."""

    def __init__(self, live_path: Path, prices_path: Path):
        self.live = _open(live_path, "schema.sql")
        self.prices = _open(prices_path, "prices.sql")

    def close(self) -> None:
        self.live.close()
        self.prices.close()

    def insert(self, table: str, rows: list[dict]) -> None:
        """Insert rows into a public table. The caller owns the transaction."""
        if rows:
            cols = list(rows[0])
            sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"
            self.live.executemany(sql, rows)

    def bid(self, day: dt.date, strategy: str) -> sqlite3.Row | None:
        return self.live.execute(
            "SELECT * FROM bids WHERE delivery_date = ? AND strategy = ?", (str(day), strategy)
        ).fetchone()

    def soc_before(self, day: dt.date, strategy: str, default: float) -> float:
        """State of charge at the start of ``day``.

        Schedules are fixed, so the level after the previous bid is known
        without waiting for prices. A missed day leaves it unchanged.
        """
        row = self.live.execute(
            "SELECT soc_end_mwh FROM bids WHERE strategy = ? AND delivery_date < ? "
            "ORDER BY delivery_date DESC LIMIT 1",
            (strategy, str(day)),
        ).fetchone()
        return default if row is None else row[0]

    def result(self, day: dt.date, strategy: str) -> sqlite3.Row | None:
        return self.live.execute(
            "SELECT * FROM daily_results WHERE delivery_date = ? AND strategy = ?", (str(day), strategy)
        ).fetchone()

    def first_day(self) -> dt.date | None:
        row = self.live.execute("SELECT MIN(delivery_date) FROM bids").fetchone()
        return None if row[0] is None else dt.date.fromisoformat(row[0])

    def series(self, table: str, day: dt.date, strategy: str, columns: list[str]) -> pd.DataFrame:
        """Stored quarter-hour values of one bid, indexed by local time."""
        rows = self.live.execute(
            f"SELECT period_start, {', '.join(columns)} FROM {table} "
            "WHERE delivery_date = ? AND strategy = ? ORDER BY period_start",
            (str(day), strategy),
        ).fetchall()
        index = pd.to_datetime([r["period_start"] for r in rows], utc=True).tz_convert(MARKET_TZ)
        return pd.DataFrame([[r[c] for c in columns] for r in rows], index=index, columns=columns, dtype=float)

    def input_seen(self, day: dt.date, series: str) -> bool:
        return (
            self.live.execute(
                "SELECT 1 FROM input_checks WHERE delivery_date = ? AND series = ? AND available = 1",
                (str(day), series),
            ).fetchone()
            is not None
        )

    def save_prices(self, zone: str, prices: pd.Series) -> None:
        """Keep the first value seen for each period; later revisions are ignored."""
        with self.prices:
            self.prices.executemany(
                "INSERT INTO prices VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [(zone, utc(t), str(t.tz_convert(MARKET_TZ).date()), float(p)) for t, p in prices.items()],
            )
