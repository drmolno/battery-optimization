-- Public tables: stored in live.db and published on the `live-data` branch.
--
-- Portable SQL (SQLite and Postgres). Timestamps are UTC text in one fixed
-- format, 2026-12-22T09:17:00Z, so alphabetical order is time order.
-- delivery_date is the local calendar day (Europe/Stockholm).
-- Rows are only ever inserted, never updated; the primary keys make a second
-- insert for the same thing fail.

-- One row per execution of a job, including runs that did nothing.
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    job           TEXT NOT NULL CHECK (job IN ('forecast', 'settle')),
    delivery_date TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    finished_at   TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('ok', 'noop', 'waiting', 'refused', 'failed')),
    message       TEXT NOT NULL,
    code_version  TEXT NOT NULL,
    run_url       TEXT
);

-- One row per delivery day and strategy: the committed decision, or the fact
-- that none was made in time.
CREATE TABLE IF NOT EXISTS bids (
    delivery_date TEXT NOT NULL,
    strategy      TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('live', 'missed')),
    created_at    TEXT NOT NULL,
    gate_closure  TEXT NOT NULL,
    code_version  TEXT NOT NULL,
    train_start   TEXT,              -- first and last training day; NULL if no model
    train_cutoff  TEXT,
    filled_inputs TEXT,              -- inputs copied from an earlier day; NULL if none
    soc_start_mwh REAL NOT NULL,
    soc_end_mwh   REAL NOT NULL,
    run_id        TEXT NOT NULL,  -- see runs; written when the run ends, so no foreign key
    PRIMARY KEY (delivery_date, strategy),
    CHECK (status = 'missed' OR created_at < gate_closure)
);

-- One row per quarter-hour and strategy.
CREATE TABLE IF NOT EXISTS forecasts (
    strategy          TEXT NOT NULL,
    period_start      TEXT NOT NULL,
    delivery_date     TEXT NOT NULL,
    price_eur_per_mwh REAL NOT NULL,
    PRIMARY KEY (strategy, period_start),
    FOREIGN KEY (delivery_date, strategy) REFERENCES bids (delivery_date, strategy)
);

-- One row per quarter-hour and strategy.
CREATE TABLE IF NOT EXISTS schedules (
    strategy      TEXT NOT NULL,
    period_start  TEXT NOT NULL,
    delivery_date TEXT NOT NULL,
    charge_mw     REAL NOT NULL,
    discharge_mw  REAL NOT NULL,
    PRIMARY KEY (strategy, period_start),
    FOREIGN KEY (delivery_date, strategy) REFERENCES bids (delivery_date, strategy)
);

-- One row per delivery day and strategy, plus perfect foresight.
CREATE TABLE IF NOT EXISTS daily_results (
    delivery_date   TEXT NOT NULL,
    strategy        TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('live', 'missed', 'benchmark')),
    revenue_eur     REAL NOT NULL,
    degradation_eur REAL NOT NULL,
    profit_eur      REAL NOT NULL,
    discharged_mwh  REAL NOT NULL,
    soc_start_mwh   REAL NOT NULL,
    soc_end_mwh     REAL NOT NULL,
    mae_eur_per_mwh REAL,            -- NULL without a forecast
    settled_at      TEXT NOT NULL,
    run_id          TEXT NOT NULL,
    PRIMARY KEY (delivery_date, strategy)
);

-- One row per run that asked whether ENTSO-E had an input for a delivery day.
CREATE TABLE IF NOT EXISTS input_checks (
    delivery_date TEXT NOT NULL,
    series        TEXT NOT NULL,
    checked_at    TEXT NOT NULL,
    available     INTEGER NOT NULL,
    run_id        TEXT NOT NULL,
    PRIMARY KEY (delivery_date, series, run_id)
);
