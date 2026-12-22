-- At which hours of the day is LEAR wrong, and in which direction?
-- Needs the private `prices` table (see README.md in this folder).
-- The hour is counted from local midnight, so on the two clock-change days a
-- year it is off by one from 03:00 on.
WITH numbered AS (
    SELECT
        f.delivery_date,
        (ROW_NUMBER() OVER (PARTITION BY f.delivery_date ORDER BY f.period_start) - 1) / 4 AS hour,
        f.price_eur_per_mwh - p.price_eur_per_mwh AS error
    FROM forecasts f
    JOIN prices p
      ON p.period_start = f.period_start AND p.zone = 'SE4'
    WHERE f.strategy = 'lear_no_wind_d0'
)
SELECT
    hour,
    COUNT(DISTINCT delivery_date)                AS days,
    ROUND(CAST(AVG(ABS(error)) AS NUMERIC), 1)   AS mean_abs_error,
    ROUND(CAST(AVG(error) AS NUMERIC), 1)        AS mean_error
FROM numbered
GROUP BY hour
ORDER BY hour;
