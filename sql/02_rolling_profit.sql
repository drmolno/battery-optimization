-- Does LEAR keep beating naive? Average daily difference over the last 28 days,
-- the same number the profit alert uses once `days_in_window` reaches 28.
WITH daily AS (
    SELECT l.delivery_date, l.profit_eur - n.profit_eur AS gain_eur
    FROM daily_results l
    JOIN daily_results n
      ON n.delivery_date = l.delivery_date AND n.strategy = 'naive'
    WHERE l.strategy = 'lear_no_wind_d0'
      AND l.status = 'live' AND n.status = 'live'
)
SELECT
    delivery_date,
    ROUND(CAST(gain_eur AS NUMERIC), 0)              AS gain_eur,
    ROUND(CAST(AVG(gain_eur) OVER w AS NUMERIC), 0)  AS gain_28_days,
    COUNT(*) OVER w                                  AS days_in_window
FROM daily
WINDOW w AS (ORDER BY delivery_date ROWS BETWEEN 27 PRECEDING AND CURRENT ROW)
ORDER BY delivery_date;
