-- Private table: stored in prices.db, never published (ENTSO-E re-use terms).
-- One row per zone and quarter-hour. Can be rebuilt from ENTSO-E at any time.
CREATE TABLE IF NOT EXISTS prices (
    zone              TEXT NOT NULL,
    period_start      TEXT NOT NULL,
    delivery_date     TEXT NOT NULL,
    price_eur_per_mwh REAL NOT NULL,
    PRIMARY KEY (zone, period_start)
);
