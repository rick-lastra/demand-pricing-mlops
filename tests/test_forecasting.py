"""Tests for walk-forward validation, forecasting metrics, and model comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from demand_pricing.config import load_settings
from demand_pricing.data.generate_data import generate_synthetic_data
from demand_pricing.data.warehouse import build_warehouse
from demand_pricing.forecasting.train_models import train_and_compare_models
from demand_pricing.forecasting.validation import (
    compute_forecast_metrics,
    generate_walk_forward_splits,
)


def test_walk_forward_splits_strict_temporal_order() -> None:
    dates = pd.date_range("2024-01-01", periods=500, freq="D")
    splits = generate_walk_forward_splits(dates, n_splits=4, horizon_days=14, min_train_days=300)

    assert len(splits) == 4
    for i, split in enumerate(splits):
        assert split.train_end < split.val_start
        assert (split.val_end - split.val_start).days == 13
        if i > 0:
            assert splits[i - 1].val_end < split.val_start
            assert splits[i - 1].train_end < split.train_end


def test_compute_forecast_metrics() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 37.0])
    metrics = compute_forecast_metrics(y_true, y_pred)

    # Sum abs error = 2 + 2 + 3 + 3 = 10; sum actual = 100 -> WAPE = 0.10
    assert metrics["wape"] == 0.1
    assert metrics["mae"] == 2.5
    assert metrics["bias"] == 0.0
    assert metrics["rmse"] > 0


def test_ml_models_beat_seasonal_baseline(tmp_path: Path) -> None:
    settings = load_settings().model_copy(deep=True)
    # Use fewer estimators for a fast CI test while preserving model ordering
    settings.forecasting.lightgbm["n_estimators"] = 80
    settings.forecasting.xgboost["n_estimators"] = 80
    settings.forecasting.n_splits = 2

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

    result = train_and_compare_models(
        settings=settings,
        features_path=proc_dir / "mart_demand_features.parquet",
        artifacts_dir=art_dir,
        enable_mlflow=False,
    )

    baseline_wape = result["comparison"]["seasonal_baseline"]["wape"]
    lgbm_wape = result["comparison"]["lightgbm"]["wape"]
    xgb_wape = result["comparison"]["xgboost"]["wape"]

    assert lgbm_wape < baseline_wape
    assert xgb_wape < baseline_wape
    assert (art_dir / "demand_model.joblib").exists()
    assert (art_dir / "forecast_metadata.json").exists()
