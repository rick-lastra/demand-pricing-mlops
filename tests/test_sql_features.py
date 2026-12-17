"""Tests for synthetic data generation and DuckDB SQL feature engineering."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from demand_pricing.config import load_settings
from demand_pricing.data.generate_data import generate_synthetic_data
from demand_pricing.data.warehouse import build_warehouse


@pytest.fixture()
def temp_warehouse(tmp_path: Path) -> dict[str, Path]:
    settings = load_settings()
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    db_path = processed_dir / "warehouse.duckdb"

    generate_synthetic_data(settings=settings, output_dir=raw_dir)
    build_warehouse(
        settings=settings,
        raw_dir=raw_dir,
        db_path=db_path,
        processed_dir=processed_dir,
    )
    return {
        "raw_dir": raw_dir,
        "processed_dir": processed_dir,
        "db_path": db_path,
    }


def test_warehouse_tables_and_columns(temp_warehouse: dict[str, Path]) -> None:
    df = pd.read_parquet(temp_warehouse["processed_dir"] / "mart_demand_features.parquet")
    expected_cols = {
        "date",
        "sku_id",
        "region_id",
        "units_sold",
        "lag_units_1",
        "lag_units_7",
        "lag_units_14",
        "lag_units_28",
        "same_dow_mean_4w",
        "roll_mean_7",
        "roll_std_7",
        "roll_mean_28",
        "price_vs_base_ratio",
        "price_vs_competitor_ratio",
        "rolling_stockout_rate_14d",
    }
    assert expected_cols.issubset(df.columns)
    assert len(df) > 0
    assert df["lag_units_28"].isna().sum() == 0
    assert df["roll_mean_7"].isna().sum() == 0
    assert not df.duplicated(subset=["date", "sku_id", "region_id"]).any()


def test_rolling_features_zero_leakage(temp_warehouse: dict[str, Path], tmp_path: Path) -> None:
    """Perturbing future demand on the last date must NOT alter features on earlier dates."""
    settings = load_settings()
    orig_features = pd.read_parquet(
        temp_warehouse["processed_dir"] / "mart_demand_features.parquet"
    )
    max_date = orig_features["date"].max()

    # Copy raw tables and heavily perturb units_sold on the very last day
    perturbed_raw = tmp_path / "raw_perturbed"
    perturbed_raw.mkdir()
    for name in ("dim_products.parquet", "dim_regions.parquet"):
        pd.read_parquet(temp_warehouse["raw_dir"] / name).to_parquet(
            perturbed_raw / name, index=False
        )

    sales = pd.read_parquet(temp_warehouse["raw_dir"] / "fact_sales_daily.parquet")
    sales.loc[sales["date"] == max_date, "units_sold"] = 999999
    sales.to_parquet(perturbed_raw / "fact_sales_daily.parquet", index=False)

    perturbed_proc = tmp_path / "processed_perturbed"
    build_warehouse(
        settings=settings,
        raw_dir=perturbed_raw,
        db_path=perturbed_proc / "warehouse.duckdb",
        processed_dir=perturbed_proc,
    )
    new_features = pd.read_parquet(perturbed_proc / "mart_demand_features.parquet")

    # Compare all rows strictly before max_date
    orig_past = orig_features[orig_features["date"] < max_date].reset_index(drop=True)
    new_past = new_features[new_features["date"] < max_date].reset_index(drop=True)
    pd.testing.assert_frame_equal(orig_past, new_past)


def test_elasticity_dataset_excludes_stockouts(temp_warehouse: dict[str, Path]) -> None:
    con = duckdb.connect(str(temp_warehouse["db_path"]), read_only=True)
    try:
        overlap = con.execute(
            """
            SELECT COUNT(*)
            FROM mart_elasticity_dataset e
            INNER JOIN stg_sales_daily s
              ON e.date = s.date AND e.sku_id = s.sku_id AND e.region_id = s.region_id
            WHERE s.stockout_flag = TRUE
            """
        ).fetchone()[0]
        assert overlap == 0
    finally:
        con.close()
