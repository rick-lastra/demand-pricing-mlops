"""Tests for log-log price elasticity estimation with statsmodels."""

from __future__ import annotations

from pathlib import Path

from demand_pricing.config import load_settings
from demand_pricing.data.generate_data import generate_synthetic_data
from demand_pricing.data.warehouse import build_warehouse
from demand_pricing.elasticity.price_elasticity import run_elasticity_estimation


def test_price_elasticity_recovery_and_significance(tmp_path: Path) -> None:
    settings = load_settings()
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"

    generate_synthetic_data(settings=settings, output_dir=raw_dir)
    build_warehouse(
        settings=settings,
        raw_dir=raw_dir,
        db_path=proc_dir / "warehouse.duckdb",
        processed_dir=proc_dir,
    )

    res_df, summary = run_elasticity_estimation(
        settings=settings,
        dataset_path=proc_dir / "mart_elasticity_dataset.parquet",
        artifacts_dir=art_dir,
        enable_mlflow=False,
    )

    assert len(res_df) == settings.data_generation.num_skus
    # Every SKU must exhibit statistically significant negative own-price elasticity
    assert (res_df["estimated_elasticity"] < 0).all()
    assert (res_df["p_value"] < 0.05).all()
    # Model should closely recover ground-truth elasticities and positive cross-price effect
    assert summary["mean_abs_error_vs_true"] < 0.15
    assert summary["mean_cross_price_elasticity"] > 0.0
    assert (art_dir / "elasticity_estimates.parquet").exists()
    assert (art_dir / "elasticity_estimates.json").exists()
