-- 01_staging_clean.sql
-- Cleans raw tables, deduplicates keys, enriches with product/region attributes
-- and calendar seasonality features.

CREATE OR REPLACE TABLE stg_sales_daily AS
WITH deduplicated_sales AS (
    SELECT
        CAST(date AS DATE) AS date,
        TRIM(sku_id) AS sku_id,
        TRIM(region_id) AS region_id,
        CAST(price AS DOUBLE) AS price,
        CAST(discount_pct AS DOUBLE) AS discount_pct,
        CAST(is_promo AS BOOLEAN) AS is_promo,
        CAST(competitor_price AS DOUBLE) AS competitor_price,
        GREATEST(CAST(units_sold AS INTEGER), 0) AS units_sold,
        GREATEST(CAST(stock_start AS INTEGER), 0) AS stock_start,
        CAST(stockout_flag AS BOOLEAN) AS stockout_flag,
        ROW_NUMBER() OVER (
            PARTITION BY date, sku_id, region_id
            ORDER BY units_sold DESC
        ) AS rn
    FROM raw_fact_sales_daily
    WHERE price > 0
      AND competitor_price > 0
),
date_bounds AS (
    SELECT MIN(date) AS min_date FROM deduplicated_sales
)
SELECT
    s.date,
    s.sku_id,
    s.region_id,
    p.category,
    p.unit_cost,
    p.base_price,
    p.min_margin_pct,
    p.true_elasticity,
    r.warehouse_capacity,
    s.price,
    s.discount_pct,
    s.is_promo,
    s.competitor_price,
    s.units_sold,
    s.stock_start,
    s.stockout_flag,
    -- Calendar & cyclical seasonality features
    EXTRACT(ISODOW FROM s.date) - 1 AS day_of_week,          -- 0=Mon .. 6=Sun
    EXTRACT(MONTH FROM s.date) AS month,
    EXTRACT(DOY FROM s.date) AS day_of_year,
    CASE WHEN EXTRACT(ISODOW FROM s.date) IN (6, 7) THEN 1 ELSE 0 END AS is_weekend,
    SIN(2.0 * PI() * EXTRACT(DOY FROM s.date) / 365.25) AS sin_doy,
    COS(2.0 * PI() * EXTRACT(DOY FROM s.date) / 365.25) AS cos_doy,
    DATEDIFF('day', b.min_date, s.date) AS days_since_start
FROM deduplicated_sales s
INNER JOIN raw_dim_products p ON s.sku_id = p.sku_id
INNER JOIN raw_dim_regions r ON s.region_id = r.region_id
CROSS JOIN date_bounds b
WHERE s.rn = 1
ORDER BY s.sku_id, s.region_id, s.date;
