"""Deterministic synthetic retail/e-commerce data generator with known price elasticity."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from demand_pricing.config import Settings, load_settings

logger = logging.getLogger(__name__)


def generate_synthetic_data(
    settings: Settings | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Generate dim_products, dim_regions, and fact_sales_daily as Parquet files."""
    settings = settings or load_settings()
    cfg = settings.data_generation
    out_dir = Path(output_dir or settings.paths.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(settings.project.seed)

    # 1. Regions dimension
    region_multipliers = {"NORTH": 0.95, "CENTRAL": 1.30, "SOUTH": 0.80}
    dim_regions = pd.DataFrame(
        [
            {
                "region_id": r.region_id,
                "warehouse_capacity": r.warehouse_capacity,
                "demand_multiplier": region_multipliers.get(r.region_id, 1.0),
            }
            for r in cfg.regions
        ]
    )

    # 2. Products dimension
    categories = list(cfg.categories.keys())
    products = []
    for idx in range(1, cfg.num_skus + 1):
        cat_name = categories[(idx - 1) % len(categories)]
        cat_cfg = cfg.categories[cat_name]
        base_price = round(float(rng.uniform(*cat_cfg.base_price_range)), 2)
        margin_ratio = float(rng.uniform(*cat_cfg.margin_ratio_range))
        unit_cost = round(base_price * (1.0 - margin_ratio), 2)
        true_elasticity = round(float(rng.uniform(*cat_cfg.elasticity_range)), 3)
        base_daily_demand = float(rng.uniform(18.0, 65.0))

        products.append(
            {
                "sku_id": f"SKU_{idx:03d}",
                "category": cat_name,
                "unit_cost": unit_cost,
                "base_price": base_price,
                "min_margin_pct": cat_cfg.min_margin_pct,
                "true_elasticity": true_elasticity,
                "base_daily_demand": round(base_daily_demand, 2),
            }
        )
    dim_products = pd.DataFrame(products)

    # 3. Daily sales fact table
    dates = pd.date_range(start=cfg.start_date, periods=cfg.num_days, freq="D")
    n_days = len(dates)
    day_idx = np.arange(n_days)
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()

    # Shared calendar seasonality: weekend lift + annual cycle + Q4 holiday bump + mild trend
    weekly_factor = np.where(dow >= 5, 1.24, np.where(dow == 4, 1.10, 0.94))
    annual_factor = 1.0 + 0.16 * np.sin(2.0 * np.pi * (doy - 30) / 365.25)
    q4_bump = np.where((dates.month == 11) | (dates.month == 12), 1.15, 1.0)
    trend_factor = 1.0 + 0.12 * (day_idx / max(n_days - 1, 1))

    sales_frames: list[pd.DataFrame] = []
    cross_elasticity = 0.25
    promo_lift = 0.18

    for prod in dim_products.itertuples(index=False):
        for reg in dim_regions.itertuples(index=False):
            # Independent price regimes (periodic list-price adjustments) + promo discounts
            # Keeping price variation partially independent of promo ensures OLS identification.
            regime_blocks = np.repeat(
                rng.uniform(0.92, 1.10, size=(n_days // 21) + 1),
                21,
            )[:n_days]
            organic_price_noise = rng.normal(1.0, 0.025, size=n_days).clip(0.92, 1.08)

            # Promo campaigns: ~14% of days in short 3-5 day bursts
            is_promo = np.zeros(n_days, dtype=bool)
            t = 0
            while t < n_days:
                if rng.random() < 0.035:
                    burst = int(rng.integers(3, 6))
                    is_promo[t : min(t + burst, n_days)] = True
                    t += burst + int(rng.integers(5, 12))
                else:
                    t += 1

            promo_discount = np.where(
                is_promo,
                rng.uniform(0.08, 0.25, size=n_days),
                0.0,
            )

            raw_price = (
                prod.base_price * regime_blocks * organic_price_noise * (1.0 - promo_discount)
            )
            # Enforce floor above unit_cost * 1.05 so prices stay economically valid
            price = np.maximum(raw_price, prod.unit_cost * 1.05).round(2)
            discount_pct = np.clip((prod.base_price - price) / prod.base_price, 0.0, 0.5).round(4)

            competitor_price = (
                prod.base_price * rng.normal(1.0, 0.06, size=n_days).clip(0.82, 1.18)
            ).round(2)

            # Expected demand (log-log price response + cross-price + promo + seasonality)
            price_effect = (price / prod.base_price) ** prod.true_elasticity
            comp_effect = (competitor_price / prod.base_price) ** cross_elasticity
            promo_effect = np.where(is_promo, 1.0 + promo_lift, 1.0)

            # Mild multiplicative log-normal noise
            noise = np.exp(rng.normal(0.0, 0.12, size=n_days))

            expected_demand = (
                prod.base_daily_demand
                * reg.demand_multiplier
                * trend_factor
                * weekly_factor
                * annual_factor
                * q4_bump
                * price_effect
                * comp_effect
                * promo_effect
                * noise
            )
            true_demand = rng.poisson(lam=np.clip(expected_demand, 0.5, 5000.0))

            # Stock level: normally 1.35x-2.0x expected demand, with ~6% supply-dip events
            supply_dip = rng.random(n_days) < 0.06
            stock_factor = np.where(
                supply_dip,
                rng.uniform(0.45, 0.90, size=n_days),
                rng.uniform(1.30, 2.10, size=n_days),
            )
            stock_start = np.maximum(np.round(expected_demand * stock_factor).astype(int), 1)
            units_sold = np.minimum(true_demand, stock_start).astype(int)
            stockout_flag = units_sold >= stock_start

            sales_frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "sku_id": prod.sku_id,
                        "region_id": reg.region_id,
                        "price": price,
                        "discount_pct": discount_pct,
                        "is_promo": is_promo,
                        "competitor_price": competitor_price,
                        "units_sold": units_sold,
                        "stock_start": stock_start,
                        "stockout_flag": stockout_flag,
                    }
                )
            )

    fact_sales_daily = pd.concat(sales_frames, ignore_index=True)
    fact_sales_daily["date"] = pd.to_datetime(fact_sales_daily["date"]).dt.date

    paths = {
        "dim_products": out_dir / "dim_products.parquet",
        "dim_regions": out_dir / "dim_regions.parquet",
        "fact_sales_daily": out_dir / "fact_sales_daily.parquet",
    }
    dim_products.to_parquet(paths["dim_products"], index=False)
    dim_regions.to_parquet(paths["dim_regions"], index=False)
    fact_sales_daily.to_parquet(paths["fact_sales_daily"], index=False)

    stockout_rate = float(fact_sales_daily["stockout_flag"].mean())
    logger.info(
        "Generated %d sales rows (%d SKUs x %d regions x %d days, stockout rate=%.2f%%)",
        len(fact_sales_daily),
        len(dim_products),
        len(dim_regions),
        n_days,
        stockout_rate * 100.0,
    )
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    paths = generate_synthetic_data()
    for name, path in paths.items():
        print(f"Saved {name}: {path}")


if __name__ == "__main__":
    main()
