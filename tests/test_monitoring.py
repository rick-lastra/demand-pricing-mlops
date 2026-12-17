"""Tests for Evidently data drift and prediction performance monitoring."""

from __future__ import annotations

from pathlib import Path

from demand_pricing.config import load_settings
from demand_pricing.data.generate_data import generate_synthetic_data
from demand_pricing.data.warehouse import build_warehouse
from demand_pricing.forecasting.train_models import train_and_compare_models
from demand_pricing.monitoring.drift_report import generate_drift_report


def test_evidently_drift_report_normal_and_simulated_shock(tmp_path: Path) -> None:
    settings = load_settings().model_copy(deep=True)
    settings.forecasting.lightgbm["n_estimators"] = 50
    settings.forecasting.xgboost["n_estimators"] = 50
    settings.forecasting.n_splits = 2

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    rep_dir = tmp_path / "reports"

    generate_synthetic_data(settings=settings, output_dir=raw_dir)
    build_warehouse(
        settings=settings,
        raw_dir=raw_dir,
        db_path=proc_dir / "warehouse.duckdb",
        processed_dir=proc_dir,
    )
    train_and_compare_models(
        settings=settings,
        features_path=proc_dir / "mart_demand_features.parquet",
        artifacts_dir=art_dir,
        enable_mlflow=False,
    )

    normal = generate_drift_report(
        settings=settings,
        features_path=proc_dir / "mart_demand_features.parquet",
        model_path=art_dir / "demand_model.joblib",
        reports_dir=rep_dir,
        simulate_drift=False,
        enable_mlflow=False,
    )
    assert (rep_dir / "drift_report.html").exists()
    assert (rep_dir / "drift_summary.json").exists()
    assert normal["reference_rows"] > 0
    assert normal["current_rows"] > 0

    shocked = generate_drift_report(
        settings=settings,
        features_path=proc_dir / "mart_demand_features.parquet",
        model_path=art_dir / "demand_model.joblib",
        reports_dir=rep_dir,
        simulate_drift=True,
        enable_mlflow=False,
    )
    assert (rep_dir / "drift_report_simulated_drift.html").exists()
    assert shocked["drifted_columns_count"] >= 4
    assert shocked["drifted_columns_share"] > normal["drifted_columns_share"]
