"""Tests for the FastAPI serving endpoints using TestClient."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from demand_pricing.api.main import create_app, load_serving_bundle
from demand_pricing.config import load_settings
from demand_pricing.data.generate_data import generate_synthetic_data
from demand_pricing.data.warehouse import build_warehouse
from demand_pricing.elasticity.price_elasticity import run_elasticity_estimation
from demand_pricing.forecasting.train_models import train_and_compare_models
from demand_pricing.monitoring.drift_report import generate_drift_report
from demand_pricing.pipelines.run_all import export_serving_snapshots


@pytest.fixture(scope="module")
def api_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    tmp_path: Path = tmp_path_factory.mktemp("api_e2e")
    settings = load_settings().model_copy(deep=True)
    settings.paths.raw_dir = tmp_path / "raw"
    settings.paths.processed_dir = tmp_path / "processed"
    settings.paths.warehouse_db = tmp_path / "processed" / "warehouse.duckdb"
    settings.paths.artifacts_dir = tmp_path / "artifacts"
    settings.paths.reports_dir = tmp_path / "reports"
    settings.forecasting.lightgbm["n_estimators"] = 50
    settings.forecasting.xgboost["n_estimators"] = 50
    settings.forecasting.n_splits = 2

    generate_synthetic_data(settings=settings)
    build_warehouse(settings=settings)
    train_and_compare_models(settings=settings, enable_mlflow=False)
    run_elasticity_estimation(settings=settings, enable_mlflow=False)
    generate_drift_report(settings=settings, simulate_drift=False, enable_mlflow=False)
    export_serving_snapshots(settings=settings)

    bundle = load_serving_bundle(settings=settings)
    app = create_app(bundle=bundle)
    with TestClient(app) as client:
        yield client


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["n_sku_regions_loaded"] == 45


def test_predict_demand_endpoint(api_client: TestClient) -> None:
    payload = {
        "items": [
            {
                "sku_id": "SKU_001",
                "region_id": "CENTRAL",
                "price": 120.0,
                "is_promo": False,
                "forecast_date": "2026-01-10",
            }
        ]
    }
    resp = api_client.post("/predict/demand", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 1
    assert body["predictions"][0]["predicted_units"] >= 0.0
    assert body["predictions"][0]["expected_revenue"] >= 0.0


def test_predict_demand_unknown_sku_returns_404(api_client: TestClient) -> None:
    resp = api_client.post(
        "/predict/demand",
        json={"items": [{"sku_id": "SKU_999", "region_id": "CENTRAL", "price": 50.0}]},
    )
    assert resp.status_code == 404


def test_optimize_pricing_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/optimize/pricing",
        json={
            "horizon_days": 7,
            "uniform_national_price": True,
            "stock_tightness": 0.9,
            "monte_carlo_simulations": 300,
            "sku_ids": ["SKU_001", "SKU_002", "SKU_003"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["optimization_summary"]["status"] == "Optimal"
    assert body["optimization_summary"]["uniform_national_price"] is True
    mc = body["monte_carlo"]["profit"]
    assert mc["p10"] <= mc["p50"] <= mc["p90"]
    assert len(body["plan"]) == 9  # 3 SKUs x 3 regions


def test_monitoring_endpoints(api_client: TestClient) -> None:
    summary_resp = api_client.get("/monitoring/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert "drifted_columns_count" in summary
    assert "current_metrics" in summary

    html_resp = api_client.get("/monitoring/report")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
