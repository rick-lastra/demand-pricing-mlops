"""Vectorized Monte Carlo simulation for pricing & inventory allocation uncertainty."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def run_monte_carlo_simulation(
    plan_df: pd.DataFrame,
    residual_rel_std: float = 0.15,
    n_simulations: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Propagate forecast and elasticity uncertainty across N Monte Carlo scenarios.

    Parameters
    ----------
    plan_df:
        DataFrame with columns: sku_id, region_id, base_price, unit_cost,
        base_demand, optimal_price, allocated_units, elasticity, elasticity_se.
    residual_rel_std:
        Relative forecast error standard deviation (from walk-forward validation).
    n_simulations:
        Number of Monte Carlo draws.
    seed:
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    n_items = len(plan_df)
    if n_items == 0:
        raise ValueError("plan_df cannot be empty.")

    base_price = plan_df["base_price"].to_numpy(dtype=float)
    unit_cost = plan_df["unit_cost"].to_numpy(dtype=float)
    base_demand = plan_df["base_demand"].to_numpy(dtype=float)
    opt_price = plan_df["optimal_price"].to_numpy(dtype=float)
    allocated = plan_df["allocated_units"].to_numpy(dtype=float)
    elast_mean = plan_df["elasticity"].to_numpy(dtype=float)
    elast_se = plan_df["elasticity_se"].to_numpy(dtype=float)

    # Sample elasticity per scenario (truncated to stay economically negative <= -0.1)
    sampled_elast = rng.normal(
        loc=elast_mean[None, :],
        scale=np.maximum(elast_se, 1e-4)[None, :],
        size=(n_simulations, n_items),
    )
    sampled_elast = np.minimum(sampled_elast, -0.10)

    # Sample multiplicative demand forecast noise
    demand_noise = rng.normal(
        loc=1.0,
        scale=max(residual_rel_std, 0.01),
        size=(n_simulations, n_items),
    )
    demand_noise = np.clip(demand_noise, 0.25, 2.50)

    price_ratio = opt_price[None, :] / base_price[None, :]
    sim_demand_opt = base_demand[None, :] * demand_noise * (price_ratio**sampled_elast)
    realized_units_opt = np.minimum(sim_demand_opt, allocated[None, :])

    unit_margin_opt = opt_price - unit_cost
    sim_profit_opt = np.sum(realized_units_opt * unit_margin_opt[None, :], axis=1)
    sim_revenue_opt = np.sum(realized_units_opt * opt_price[None, :], axis=1)

    # Baseline policy under identical demand draws (base_price, capped by base_demand allocation)
    sim_demand_base = base_demand[None, :] * demand_noise
    realized_units_base = np.minimum(sim_demand_base, base_demand[None, :])
    unit_margin_base = base_price - unit_cost
    sim_profit_base = np.sum(realized_units_base * unit_margin_base[None, :], axis=1)

    stockout_events = sim_demand_opt > (allocated[None, :] + 1e-6)
    item_stockout_prob = np.mean(stockout_events, axis=0)
    any_stockout_rate = float(np.mean(stockout_events))
    prob_beat_baseline = float(np.mean(sim_profit_opt >= sim_profit_base))

    def _quantiles(arr: np.ndarray) -> dict[str, float]:
        return {
            "mean": round(float(np.mean(arr)), 2),
            "std": round(float(np.std(arr)), 2),
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
        }

    top_risk_idx = np.argsort(item_stockout_prob)[::-1][:5]
    top_stockout_risks = [
        {
            "sku_id": str(plan_df.iloc[i]["sku_id"]),
            "region_id": str(plan_df.iloc[i]["region_id"]),
            "stockout_prob": round(float(item_stockout_prob[i]), 4),
        }
        for i in top_risk_idx
    ]

    return {
        "n_simulations": n_simulations,
        "residual_rel_std": round(float(residual_rel_std), 4),
        "profit": _quantiles(sim_profit_opt),
        "revenue": _quantiles(sim_revenue_opt),
        "baseline_profit_p50": round(float(np.percentile(sim_profit_base, 50)), 2),
        "prob_beat_baseline_profit": round(prob_beat_baseline, 4),
        "avg_item_stockout_prob": round(any_stockout_rate, 4),
        "top_stockout_risks": top_stockout_risks,
    }
