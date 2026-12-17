"""Tests for PuLP MILP pricing/inventory optimization and Monte Carlo simulation."""

from __future__ import annotations

import pandas as pd

from demand_pricing.optimization.monte_carlo import run_monte_carlo_simulation
from demand_pricing.optimization.optimizer import optimize_pricing_and_inventory


def _sample_items() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sku_id": "SKU_001",
                "region_id": "NORTH",
                "base_price": 100.0,
                "unit_cost": 60.0,
                "min_margin_pct": 0.25,
                "elasticity": -1.8,
                "elasticity_se": 0.08,
                "base_demand": 200.0,
            },
            {
                "sku_id": "SKU_001",
                "region_id": "CENTRAL",
                "base_price": 100.0,
                "unit_cost": 60.0,
                "min_margin_pct": 0.25,
                "elasticity": -1.8,
                "elasticity_se": 0.08,
                "base_demand": 300.0,
            },
            {
                "sku_id": "SKU_002",
                "region_id": "NORTH",
                "base_price": 50.0,
                "unit_cost": 25.0,
                "min_margin_pct": 0.30,
                "elasticity": -1.1,
                "elasticity_se": 0.07,
                "base_demand": 250.0,
            },
            {
                "sku_id": "SKU_002",
                "region_id": "CENTRAL",
                "base_price": 50.0,
                "unit_cost": 25.0,
                "min_margin_pct": 0.30,
                "elasticity": -1.1,
                "elasticity_se": 0.07,
                "base_demand": 220.0,
            },
        ]
    )


def test_optimizer_respects_constraints_and_improves_profit() -> None:
    items = _sample_items()
    stock_limits = {"SKU_001": 420.0, "SKU_002": 400.0}
    region_caps = {"NORTH": 400.0, "CENTRAL": 450.0}

    plan_df, summary = optimize_pricing_and_inventory(
        items_df=items,
        region_capacities=region_caps,
        sku_stock_limits=stock_limits,
        uniform_national_price=False,
    )

    assert summary["status"] == "Optimal"
    assert summary["optimal_profit"] >= summary["baseline_profit"]

    # Check SKU stock constraints
    for sku_id, limit in stock_limits.items():
        used = plan_df.loc[plan_df["sku_id"] == sku_id, "allocated_units"].sum()
        assert used <= limit + 1e-4

    # Check regional warehouse capacity constraints
    for reg_id, cap in region_caps.items():
        used = plan_df.loc[plan_df["region_id"] == reg_id, "allocated_units"].sum()
        assert used <= cap + 1e-4

    # Check minimum margin guardrails
    assert (plan_df["optimal_margin_pct"] >= plan_df["min_margin_pct"] - 1e-4).all()


def test_optimizer_uniform_national_price_flag() -> None:
    items = _sample_items()
    stock_limits = {"SKU_001": 420.0, "SKU_002": 400.0}
    region_caps = {"NORTH": 380.0, "CENTRAL": 450.0}

    plan_df, summary = optimize_pricing_and_inventory(
        items_df=items,
        region_capacities=region_caps,
        sku_stock_limits=stock_limits,
        uniform_national_price=True,
    )

    assert summary["status"] == "Optimal"
    assert summary["uniform_national_price"] is True
    # Each SKU must have exactly 1 unique price across all regions
    for _, grp in plan_df.groupby("sku_id"):
        assert grp["optimal_price"].nunique() == 1


def test_monte_carlo_quantiles_and_probabilities() -> None:
    items = _sample_items()
    plan_df, _ = optimize_pricing_and_inventory(
        items_df=items,
        region_capacities={"NORTH": 400.0, "CENTRAL": 450.0},
        sku_stock_limits={"SKU_001": 420.0, "SKU_002": 400.0},
    )

    mc = run_monte_carlo_simulation(plan_df, residual_rel_std=0.15, n_simulations=500, seed=42)
    assert mc["profit"]["p10"] <= mc["profit"]["p50"] <= mc["profit"]["p90"]
    assert mc["revenue"]["p10"] <= mc["revenue"]["p50"] <= mc["revenue"]["p90"]
    assert 0.0 <= mc["avg_item_stockout_prob"] <= 1.0
    assert 0.0 <= mc["prob_beat_baseline_profit"] <= 1.0
