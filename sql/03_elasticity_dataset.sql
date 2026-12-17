-- 03_elasticity_dataset.sql
-- Builds uncensored log-log dataset for price elasticity estimation (statsmodels).
-- Excludes stockout days where observed units_sold is right-censored by stock_start.

CREATE OR REPLACE TABLE mart_elasticity_dataset AS
SELECT
    date,
    sku_id,
    region_id,
    category,
    unit_cost,
    base_price,
    min_margin_pct,
    true_elasticity,
    price,
    competitor_price,
    CAST(is_promo AS INTEGER) AS is_promo,
    units_sold,
    LN(CAST(units_sold AS DOUBLE)) AS log_units,
    LN(price) AS log_price,
    LN(competitor_price) AS log_competitor_price,
    day_of_week,
    month,
    is_weekend,
    sin_doy,
    cos_doy,
    days_since_start
FROM stg_sales_daily
WHERE stockout_flag = FALSE
  AND units_sold > 0
  AND price > 0
  AND competitor_price > 0
ORDER BY sku_id, region_id, date;
