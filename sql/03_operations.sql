-- How close to the deadline was each forecast stored, and how many attempts did
-- the day take? Timestamps are UTC text, so the minutes are cut out by position.
WITH attempts AS (
    SELECT
        delivery_date,
        COUNT(*)                                            AS runs,
        SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END)  AS failed_runs
    FROM runs
    WHERE job = 'forecast'
    GROUP BY delivery_date
)
SELECT
    b.delivery_date,
    b.strategy,
    b.status,
    CASE WHEN b.status = 'live' THEN
        60 * (CAST(SUBSTR(b.gate_closure, 12, 2) AS INTEGER) - CAST(SUBSTR(b.created_at, 12, 2) AS INTEGER))
           + (CAST(SUBSTR(b.gate_closure, 15, 2) AS INTEGER) - CAST(SUBSTR(b.created_at, 15, 2) AS INTEGER))
    END                          AS minutes_before_gate,
    COALESCE(a.runs, 0)          AS runs,
    COALESCE(a.failed_runs, 0)   AS failed_runs,
    b.filled_inputs
FROM bids b
LEFT JOIN attempts a ON a.delivery_date = b.delivery_date
ORDER BY b.delivery_date, b.strategy;
