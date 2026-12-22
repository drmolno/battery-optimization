-- At what average prices does each strategy buy and sell?
-- Needs the private `prices` table (see README.md in this folder).
-- 0.25 turns MW during a quarter-hour into MWh.
SELECT
    s.strategy,
    ROUND(CAST(SUM(s.charge_mw) * 0.25 AS NUMERIC), 1)     AS bought_mwh,
    ROUND(CAST(SUM(s.discharge_mw) * 0.25 AS NUMERIC), 1)  AS sold_mwh,
    ROUND(CAST(SUM(s.charge_mw * p.price_eur_per_mwh) / NULLIF(SUM(s.charge_mw), 0) AS NUMERIC), 1)       AS avg_buy_price,
    ROUND(CAST(SUM(s.discharge_mw * p.price_eur_per_mwh) / NULLIF(SUM(s.discharge_mw), 0) AS NUMERIC), 1) AS avg_sell_price
FROM schedules s
JOIN prices p
  ON p.period_start = s.period_start AND p.zone = 'SE4'
GROUP BY s.strategy
ORDER BY s.strategy;
