"""FastAPI application exposing demand forecasting, PuLP optimization, and Evidently monitoring."""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from demand_pricing import __version__
from demand_pricing.api.schemas import (
    DemandPredictionOutput,
    DemandPredictionRequest,
    DemandPredictionResponse,
    HealthResponse,
    OptimizationRequest,
    OptimizationResponse,
)
from demand_pricing.config import Settings, load_settings
from demand_pricing.forecasting.train_models import FEATURE_COLS
from demand_pricing.optimization.monte_carlo import run_monte_carlo_simulation
from demand_pricing.optimization.optimizer import optimize_pricing_and_inventory


@dataclass
class ServingBundle:
    """In-memory serving artifacts loaded once at FastAPI startup."""

    settings: Settings
    model: Any
    forecast_metadata: dict[str, Any]
    elasticity_df: pd.DataFrame
    latest_features_df: pd.DataFrame
    regions_df: pd.DataFrame
    drift_summary_path: Path
    drift_html_path: Path


def load_serving_bundle(settings: Settings | None = None) -> ServingBundle:
    """Load champion model, elasticity table, latest feature snapshot, and monitoring paths."""
    settings = settings or load_settings()
    art_dir = settings.paths.artifacts_dir

    model_path = art_dir / "demand_model.joblib"
    meta_path = art_dir / "forecast_metadata.json"
    elast_path = art_dir / "elasticity_estimates.parquet"

    for required in (model_path, meta_path, elast_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Required serving artifact not found: {required}. Run `make pipeline` first."
            )

    model = joblib.load(model_path)
    forecast_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    elasticity_df = pd.read_parquet(elast_path)

    # Prefer compact snapshot in artifacts/ (for lightweight Docker images)
    snapshot_path = art_dir / "latest_features_snapshot.parquet"
    if snapshot_path.exists():
        latest_features_df = pd.read_parquet(snapshot_path)
    else:
        full_feat = pd.read_parquet(settings.paths.processed_dir / "mart_demand_features.parquet")
        full_feat["date"] = pd.to_datetime(full_feat["date"])
        latest_features_df = full_feat[full_feat["date"] == full_feat["date"].max()].copy()

    regions_art = art_dir / "regions.parquet"
    if regions_art.exists():
        regions_df = pd.read_parquet(regions_art)
    else:
        regions_df = pd.read_parquet(settings.paths.raw_dir / "dim_regions.parquet")

    return ServingBundle(
        settings=settings,
        model=model,
        forecast_metadata=forecast_metadata,
        elasticity_df=elasticity_df,
        latest_features_df=latest_features_df,
        regions_df=regions_df,
        drift_summary_path=settings.paths.reports_dir / "drift_summary.json",
        drift_html_path=settings.paths.reports_dir / "drift_report.html",
    )


def create_app(bundle: ServingBundle | None = None) -> FastAPI:
    """FastAPI app factory supporting dependency injection in tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if bundle is not None:
            app.state.bundle = bundle
        else:
            app.state.bundle = load_serving_bundle()
        yield

    app = FastAPI(
        title="Demand Forecasting & Pricing Optimization API",
        description=(
            "MLOps portfolio API serving walk-forward LightGBM/XGBoost demand forecasts, "
            "statsmodels price elasticity, PuLP MILP pricing/inventory optimization with "
            "Monte Carlo simulation, and Evidently drift monitoring."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        b: ServingBundle = app.state.bundle
        return HealthResponse(
            status="ok",
            version=__version__,
            champion_model=str(b.forecast_metadata.get("champion_model", "unknown")),
            n_sku_regions_loaded=int(len(b.latest_features_df)),
        )

    @app.post("/predict/demand", response_model=DemandPredictionResponse, tags=["forecasting"])
    def predict_demand(request: DemandPredictionRequest) -> DemandPredictionResponse:
        b: ServingBundle = app.state.bundle
        rows: list[pd.Series] = []

        for item in request.items:
            match = b.latest_features_df[
                (b.latest_features_df["sku_id"] == item.sku_id)
                & (b.latest_features_df["region_id"] == item.region_id)
            ]
            if match.empty:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown (sku_id={item.sku_id}, region_id={item.region_id}).",
                )

            row = match.iloc[0].copy()
            base_price = float(row["base_price"])
            comp_price = (
                float(item.competitor_price)
                if item.competitor_price is not None
                else float(row["competitor_price"])
            )

            row["price"] = float(item.price)
            row["is_promo"] = int(item.is_promo)
            row["competitor_price"] = comp_price
            row["discount_pct"] = max(0.0, min(0.5, (base_price - item.price) / base_price))
            row["price_vs_base_ratio"] = item.price / base_price
            row["price_vs_competitor_ratio"] = item.price / comp_price

            if item.forecast_date is not None:
                doy = item.forecast_date.timetuple().tm_yday
                dow = item.forecast_date.weekday()
                row["day_of_week"] = dow
                row["month"] = item.forecast_date.month
                row["is_weekend"] = 1 if dow >= 5 else 0
                row["sin_doy"] = math.sin(2.0 * math.pi * doy / 365.25)
                row["cos_doy"] = math.cos(2.0 * math.pi * doy / 365.25)

            rows.append(row)

        X_pred = pd.DataFrame(rows)[FEATURE_COLS]
        preds = np.clip(b.model.predict(X_pred), 0.0, None)

        outputs: list[DemandPredictionOutput] = []
        for item, row, pred_units in zip(request.items, rows, preds, strict=True):
            units = round(float(pred_units), 2)
            unit_cost = float(row["unit_cost"])
            outputs.append(
                DemandPredictionOutput(
                    sku_id=item.sku_id,
                    region_id=item.region_id,
                    price=item.price,
                    is_promo=item.is_promo,
                    predicted_units=units,
                    expected_revenue=round(units * item.price, 2),
                    expected_profit=round(units * (item.price - unit_cost), 2),
                )
            )

        return DemandPredictionResponse(
            champion_model=str(b.forecast_metadata.get("champion_model", "unknown")),
            predictions=outputs,
        )

    @app.post("/optimize/pricing", response_model=OptimizationResponse, tags=["optimization"])
    def optimize_pricing(request: OptimizationRequest) -> OptimizationResponse:
        b: ServingBundle = app.state.bundle
        latest_df = b.latest_features_df.copy()

        if request.sku_ids:
            latest_df = latest_df[latest_df["sku_id"].isin(request.sku_ids)].copy()
            if latest_df.empty:
                raise HTTPException(
                    status_code=404,
                    detail=f"None of the requested sku_ids were found: {request.sku_ids}",
                )

        # Predict base demand at base_price (no promo) scaled to horizon_days
        base_features = latest_df.copy()
        base_features["price"] = base_features["base_price"]
        base_features["discount_pct"] = 0.0
        base_features["is_promo"] = 0
        base_features["price_vs_base_ratio"] = 1.0
        base_features["price_vs_competitor_ratio"] = (
            base_features["base_price"] / base_features["competitor_price"]
        )
        daily_pred = np.clip(b.model.predict(base_features[FEATURE_COLS]), 1.0, None)
        latest_df["base_demand"] = daily_pred * request.horizon_days

        items_df = latest_df[["sku_id", "region_id", "base_demand"]].merge(
            b.elasticity_df[
                [
                    "sku_id",
                    "base_price",
                    "unit_cost",
                    "min_margin_pct",
                    "estimated_elasticity",
                    "std_error",
                ]
            ],
            on="sku_id",
            how="inner",
        )
        items_df = items_df.rename(
            columns={"estimated_elasticity": "elasticity", "std_error": "elasticity_se"}
        )

        region_capacities = {
            str(r.region_id): float(r.warehouse_capacity) * request.horizon_days
            for r in b.regions_df.itertuples(index=False)
        }
        sku_stock_limits = {
            str(sku): round(float(grp["base_demand"].sum()) * request.stock_tightness, 2)
            for sku, grp in items_df.groupby("sku_id")
        }

        plan_df, opt_summary = optimize_pricing_and_inventory(
            items_df=items_df,
            region_capacities=region_capacities,
            sku_stock_limits=sku_stock_limits,
            price_multipliers=b.settings.optimization.price_multipliers,
            uniform_national_price=request.uniform_national_price,
        )
        mc_summary = run_monte_carlo_simulation(
            plan_df=plan_df,
            residual_rel_std=float(b.forecast_metadata.get("residual_rel_std", 0.15)),
            n_simulations=request.monte_carlo_simulations,
            seed=b.settings.project.seed,
        )

        return OptimizationResponse(
            horizon_days=request.horizon_days,
            optimization_summary=opt_summary,
            monte_carlo=mc_summary,
            plan=plan_df.to_dict(orient="records"),
        )

    @app.get("/monitoring/summary", tags=["monitoring"])
    def monitoring_summary() -> dict[str, Any]:
        b: ServingBundle = app.state.bundle
        if not b.drift_summary_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Monitoring summary not found. Run `make monitor` first.",
            )
        return json.loads(b.drift_summary_path.read_text(encoding="utf-8"))

    @app.get("/monitoring/report", response_class=HTMLResponse, tags=["monitoring"])
    def monitoring_report_html() -> HTMLResponse:
        b: ServingBundle = app.state.bundle
        if not b.drift_html_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Evidently HTML report not found. Run `make monitor` first.",
            )
        return HTMLResponse(content=b.drift_html_path.read_text(encoding="utf-8"))

    return app


app = create_app()
