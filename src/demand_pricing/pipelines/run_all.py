"""End-to-end CLI pipeline: Data -> DuckDB SQL -> Forecasting -> Elasticity -> Opt -> Monitoring."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from demand_pricing.config import Settings, load_settings
from demand_pricing.data.generate_data import generate_synthetic_data
from demand_pricing.data.warehouse import build_warehouse
from demand_pricing.elasticity.price_elasticity import run_elasticity_estimation
from demand_pricing.forecasting.train_models import train_and_compare_models
from demand_pricing.monitoring.drift_report import generate_drift_report
from demand_pricing.optimization.optimizer import run_optimization_pipeline

logger = logging.getLogger(__name__)


def export_serving_snapshots(settings: Settings) -> None:
    """Save compact SKU-region latest feature snapshot & regions table into artifacts/ for API."""
    art_dir = settings.paths.artifacts_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_parquet(settings.paths.processed_dir / "mart_demand_features.parquet")
    features_df["date"] = pd.to_datetime(features_df["date"])
    latest_date = features_df["date"].max()
    latest_df = features_df[features_df["date"] == latest_date].copy()
    latest_df.to_parquet(art_dir / "latest_features_snapshot.parquet", index=False)

    regions_df = pd.read_parquet(settings.paths.raw_dir / "dim_regions.parquet")
    regions_df.to_parquet(art_dir / "regions.parquet", index=False)
    logger.info("Exported compact serving snapshots (%d rows) to %s", len(latest_df), art_dir)


def run_all(enable_mlflow: bool = True) -> None:
    """Execute all pipeline stages sequentially."""
    settings = load_settings()

    logger.info("=== Stage 1/6: Synthetic Data Generation ===")
    generate_synthetic_data(settings=settings)

    logger.info("=== Stage 2/6: DuckDB SQL Feature Warehouse ===")
    build_warehouse(settings=settings)

    logger.info("=== Stage 3/6: Walk-Forward Forecasting (Baseline, LightGBM, XGBoost) ===")
    train_and_compare_models(settings=settings, enable_mlflow=enable_mlflow)

    logger.info("=== Stage 4/6: Price Elasticity Estimation (statsmodels Log-Log OLS) ===")
    run_elasticity_estimation(settings=settings, enable_mlflow=enable_mlflow)

    logger.info("=== Stage 5/6: Pricing & Inventory Optimization (PuLP) + Monte Carlo ===")
    run_optimization_pipeline(settings=settings, enable_mlflow=enable_mlflow)

    logger.info("=== Stage 6/6: Drift Monitoring (Evidently) & Serving Snapshots ===")
    generate_drift_report(settings=settings, simulate_drift=False, enable_mlflow=enable_mlflow)
    export_serving_snapshots(settings=settings)

    logger.info("=== Full MLOps pipeline completed successfully ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full demand-pricing-mlops pipeline.")
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking (useful for lightweight Docker builds).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_all(enable_mlflow=not args.no_mlflow)


if __name__ == "__main__":
    main()
