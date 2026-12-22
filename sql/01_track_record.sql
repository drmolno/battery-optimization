-- How has each strategy done since the start?
-- Missed days count as zero profit. The error is averaged over live days only.
SELECT
    r.strategy,
    MIN(r.delivery_date)                                               AS first_day,
    MAX(r.delivery_date)                                               AS last_day,
    SUM(CASE WHEN r.status = 'missed' THEN 0 ELSE 1 END)               AS days_run,
    SUM(CASE WHEN r.status = 'missed' THEN 1 ELSE 0 END)               AS days_missed,
    ROUND(CAST(AVG(r.profit_eur) AS NUMERIC), 0)                       AS eur_per_day,
    ROUND(CAST(100 * SUM(r.profit_eur) / NULLIF(SUM(b.profit_eur), 0) AS NUMERIC), 1) AS pct_of_perfect_foresight,
    ROUND(CAST(AVG(r.mae_eur_per_mwh) AS NUMERIC), 1)                  AS mean_abs_error
FROM daily_results r
JOIN daily_results b
  ON b.delivery_date = r.delivery_date AND b.strategy = 'perfect_foresight'
GROUP BY r.strategy
ORDER BY eur_per_day DESC;
