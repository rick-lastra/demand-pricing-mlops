-- 02_feature_engineering.sql
-- Temporal feature engineering using chained CTEs and strict zero-leakage
-- SQL Window Functions (all rolling windows end at 1 PRECEDING).

CREATE OR REPLACE TABLE mart_demand_features AS
WITH base AS (
    SELECT
        date,
        sku_id,
        region_id,
        category,
        unit_cost,
        base_price,
        min_margin_pct,
        warehouse_capacity,
        price,
        discount_pct,
        CAST(is_promo AS INTEGER) AS is_promo,
        competitor_price,
        units_sold,
        stock_start,
        CAST(stockout_flag AS INTEGER) AS stockout_flag,
        day_of_week,
        month,
        day_of_year,
        is_weekend,
        sin_doy,
        cos_doy,
        days_since_start
    FROM stg_sales_daily
),
lagged_and_rolling AS (
    SELECT
        b.*,
        -- Demand lags (strictly historical)
        LAG(units_sold, 1) OVER w AS lag_units_1,
        LAG(units_sold, 7) OVER w AS lag_units_7,
        LAG(units_sold, 14) OVER w AS lag_units_14,
        LAG(units_sold, 21) OVER w AS lag_units_21,
        LAG(units_sold, 28) OVER w AS lag_units_28,

        -- Rolling demand statistics (strictly 1 PRECEDING -> zero target leakage)
        AVG(units_sold) OVER (
            PARTITION BY sku_id, region_id
            ORDER BY date
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS roll_mean_7,
        STDDEV_SAMP(units_sold) OVER (
            PARTITION BY sku_id, region_id
            ORDER BY date
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ) AS roll_std_7,
        AVG(units_sold) OVER (
            PARTITION BY sku_id, region_id
            ORDER BY date
            ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
        ) AS roll_mean_14,
        AVG(units_sold) OVER (
            PARTITION BY sku_id, region_id
            ORDER BY date
            ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
        ) AS roll_mean_28,
        MAX(units_sold) OVER (
            PARTITION BY sku_id, region_id
            ORDER BY date
            ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING
        ) AS roll_max_28,

        -- Historical stockout censorship rate
        AVG(stockout_flag) OVER (
            PARTITION BY sku_id, region_id
            ORDER BY date
            ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
        ) AS rolling_stockout_rate_14d,

        -- Price dynamics
        price / NULLIF(base_price, 0) AS price_vs_base_ratio,
        price / NULLIF(competitor_price, 0) AS price_vs_competitor_ratio,
        LAG(price, 7) OVER w AS lag_price_7,
        (price - LAG(price, 7) OVER w) / NULLIF(LAG(price, 7) OVER w, 0) AS price_change_7d,

        -- Historical promo intensity
        AVG(is_promo) OVER (
            PARTITION BY sku_id, region_id
            ORDER BY date
            ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
        ) AS rolling_promo_rate_14d
    FROM base b
    WINDOW w AS (
        PARTITION BY sku_id, region_id
        ORDER BY date
    )
),
final_features AS (
    SELECT
        date,
        sku_id,
        region_id,
        category,
        unit_cost,
        base_price,
        min_margin_pct,
        warehouse_capacity,
        price,
        discount_pct,
        is_promo,
        competitor_price,
        units_sold,
        stock_start,
        stockout_flag,
        day_of_week,
        month,
        day_of_year,
        is_weekend,
        sin_doy,
        cos_doy,
        days_since_start,
        lag_units_1,
        lag_units_7,
        lag_units_14,
        lag_units_28,
        -- Same-day-of-week average over the last 4 weeks
        (
            COALESCE(lag_units_7, 0)
            + COALESCE(lag_units_14, 0)
            + COALESCE(lag_units_21, 0)
            + COALESCE(lag_units_28, 0)
        ) / NULLIF(
            (CASE WHEN lag_units_7 IS NOT NULL THEN 1 ELSE 0 END)
            + (CASE WHEN lag_units_14 IS NOT NULL THEN 1 ELSE 0 END)
            + (CASE WHEN lag_units_21 IS NOT NULL THEN 1 ELSE 0 END)
            + (CASE WHEN lag_units_28 IS NOT NULL THEN 1 ELSE 0 END),
            0
        ) AS same_dow_mean_4w,
        roll_mean_7,
        COALESCE(roll_std_7, 0.0) AS roll_std_7,
        roll_mean_14,
        roll_mean_28,
        roll_max_28,
        COALESCE(rolling_stockout_rate_14d, 0.0) AS rolling_stockout_rate_14d,
        price_vs_base_ratio,
        price_vs_competitor_ratio,
        COALESCE(price_change_7d, 0.0) AS price_change_7d,
        COALESCE(rolling_promo_rate_14d, 0.0) AS rolling_promo_rate_14d
    FROM lagged_and_rolling
)
SELECT *
FROM final_features
WHERE lag_units_28 IS NOT NULL
ORDER BY date, sku_id, region_id;
