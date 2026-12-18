"""Pydantic request and response schemas for the FastAPI serving layer."""

from __future__ import annotations

from datetime import date as date_type
from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    champion_model: str
    n_sku_regions_loaded: int


class DemandPredictionItem(BaseModel):
    sku_id: str = Field(..., examples=["SKU_001"])
    region_id: str = Field(..., examples=["CENTRAL"])
    price: float = Field(..., gt=0, examples=[120.0])
    is_promo: bool = Field(default=False, examples=[False])
    competitor_price: float | None = Field(default=None, gt=0, examples=[125.0])
    forecast_date: date_type | None = Field(default=None, examples=["2026-01-05"])


class DemandPredictionRequest(BaseModel):
    items: list[DemandPredictionItem] = Field(..., min_length=1)


class DemandPredictionOutput(BaseModel):
    sku_id: str
    region_id: str
    price: float
    is_promo: bool
    predicted_units: float
    expected_revenue: float
    expected_profit: float


class DemandPredictionResponse(BaseModel):
    champion_model: str
    predictions: list[DemandPredictionOutput]


class OptimizationRequest(BaseModel):
    horizon_days: int = Field(default=7, ge=1, le=90)
    uniform_national_price: bool = Field(default=False)
    stock_tightness: float = Field(default=0.90, gt=0.1, le=2.0)
    monte_carlo_simulations: int = Field(default=1000, ge=100, le=5000)
    sku_ids: list[str] | None = Field(default=None, examples=[["SKU_001", "SKU_002"]])


class OptimizationResponse(BaseModel):
    horizon_days: int
    optimization_summary: dict[str, Any]
    monte_carlo: dict[str, Any]
    plan: list[dict[str, Any]]
