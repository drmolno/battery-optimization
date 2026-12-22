-- Are ENTSO-E's forecasts for the next day published before the auction closes?
-- This decides whether a LEAR variant with tomorrow's wind forecast is possible.
WITH gates AS (
    SELECT delivery_date, MIN(gate_closure) AS gate_closure
    FROM bids
    GROUP BY delivery_date
),
in_time AS (
    SELECT c.series, c.delivery_date, MAX(c.available) AS seen
    FROM input_checks c
    JOIN gates g ON g.delivery_date = c.delivery_date
    WHERE c.checked_at < g.gate_closure
    GROUP BY c.series, c.delivery_date
)
SELECT
    series,
    COUNT(*)                                             AS days_checked,
    SUM(seen)                                            AS days_in_time,
    ROUND(CAST(100.0 * SUM(seen) / COUNT(*) AS NUMERIC), 0) AS pct_in_time
FROM in_time
GROUP BY series
ORDER BY series;
