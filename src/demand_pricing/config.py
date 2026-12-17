"""Typed configuration loader for demand-pricing-mlops."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class ProjectConfig(BaseModel):
    name: str = "demand-pricing-mlops"
    seed: int = 42


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    warehouse_db: Path = Path("data/processed/warehouse.duckdb")
    sql_dir: Path = Path("sql")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports/evidently")
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"

    def resolve(self, root: Path = PROJECT_ROOT) -> PathsConfig:
        """Return a copy with relative filesystem paths resolved against root."""
        return PathsConfig(
            raw_dir=root / self.raw_dir if not self.raw_dir.is_absolute() else self.raw_dir,
            processed_dir=(
                root / self.processed_dir
                if not self.processed_dir.is_absolute()
                else self.processed_dir
            ),
            warehouse_db=(
                root / self.warehouse_db
                if not self.warehouse_db.is_absolute()
                else self.warehouse_db
            ),
            sql_dir=root / self.sql_dir if not self.sql_dir.is_absolute() else self.sql_dir,
            artifacts_dir=(
                root / self.artifacts_dir
                if not self.artifacts_dir.is_absolute()
                else self.artifacts_dir
            ),
            reports_dir=(
                root / self.reports_dir
                if not self.reports_dir.is_absolute()
                else self.reports_dir
            ),
            mlflow_tracking_uri=self.mlflow_tracking_uri,
        )


class RegionConfig(BaseModel):
    region_id: str
    warehouse_capacity: int


class CategoryConfig(BaseModel):
    elasticity_range: tuple[float, float]
    base_price_range: tuple[float, float]
    margin_ratio_range: tuple[float, float]
    min_margin_pct: float


class DataGenerationConfig(BaseModel):
    start_date: str = "2024-01-01"
    num_days: int = 730
    num_skus: int = 15
    regions: list[RegionConfig]
    categories: dict[str, CategoryConfig]


class ForecastingConfig(BaseModel):
    horizon_days: int = 14
    n_splits: int = 4
    min_train_days: int = 365
    target_col: str = "units_sold"
    lightgbm: dict[str, Any] = Field(default_factory=dict)
    xgboost: dict[str, Any] = Field(default_factory=dict)


class ElasticityConfig(BaseModel):
    min_observations_per_sku: int = 30
    exclude_stockouts: bool = True
    confidence_level: float = 0.95


class OptimizationConfig(BaseModel):
    price_multipliers: list[float] = Field(
        default_factory=lambda: [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
    )
    max_price_change_pct: float = 0.15
    default_horizon_days: int = 7
    monte_carlo_simulations: int = 1000


class MonitoringConfig(BaseModel):
    reference_days: int = 180
    current_days: int = 30


class Settings(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    data_generation: DataGenerationConfig
    forecasting: ForecastingConfig
    elasticity: ElasticityConfig
    optimization: OptimizationConfig
    monitoring: MonitoringConfig


@lru_cache(maxsize=1)
def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load and validate project settings from YAML."""
    env_path = os.getenv("APP_CONFIG_PATH")
    path = Path(config_path or env_path or DEFAULT_CONFIG_PATH)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    settings = Settings.model_validate(raw)
    settings.paths = settings.paths.resolve(PROJECT_ROOT)
    return settings
