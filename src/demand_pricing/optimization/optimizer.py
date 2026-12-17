"""MILP price & inventory allocation optimizer using PuLP 4 + HiGHS solver."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import pulp

from demand_pricing.config import PROJECT_ROOT, Settings, load_settings
from demand_pricing.forecasting.train_models import FEATURE_COLS
from demand_pricing.optimization.monte_carlo import run_monte_carlo_simulation

logger = logging.getLogger(__name__)


def optimize_pricing_and_inventory(
    items_df: pd.DataFrame,
    region_capacities: dict[str, float],
    sku_stock_limits: dict[str, float],
    price_multipliers: list[float] | None = None,
    uniform_national_price: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Solve exact linearized MILP for discrete pricing and inventory allocation.

    Each (sku_id, region_id) selects a discrete price multiplier `k` from
    `price_multipliers` (either independently per region or uniformly across
    all regions for each SKU when `uniform_national_price=True`) to maximize
    total gross profit subject to SKU stock, regional warehouse capacity, and
    minimum margin guardrails.
    """
    multipliers = price_multipliers or [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
    df = items_df.copy().reset_index(drop=True)

    prob = pulp.LpProblem("Demand_Pricing_Inventory_Optimization", pulp.LpMaximize)

    # Precompute valid candidate prices & expected demand per (sku, region, k)
    skus = sorted(df["sku_id"].unique().tolist())
    sku_valid_ks: dict[str, list[int]] = {}
    sku_prices: dict[tuple[str, int], float] = {}

    for sku_id, grp in df.groupby("sku_id"):
        base_price = float(grp["base_price"].iloc[0])
        unit_cost = float(grp["unit_cost"].iloc[0])
        min_margin = float(grp["min_margin_pct"].iloc[0])

        valid_ks: list[int] = []
        for k, mult in enumerate(multipliers):
            cand_price = round(base_price * mult, 2)
            margin_pct = (cand_price - unit_cost) / cand_price if cand_price > 0 else -1.0
            sku_prices[(sku_id, k)] = cand_price
            if margin_pct >= min_margin - 1e-9:
                valid_ks.append(k)

        if not valid_ks:
            # Fallback to highest candidate price so the problem stays feasible
            valid_ks = [len(multipliers) - 1]
        sku_valid_ks[sku_id] = valid_ks

    # Decision variables
    # y[(sku, k)] when uniform_national_price=True, else x[(sku, region, k)]
    choice_vars: dict[tuple[Any, ...], pulp.LpVariable] = {}
    unit_vars: dict[tuple[str, str, int], pulp.LpVariable] = {}
    expected_demand_lookup: dict[tuple[str, str, int], float] = {}

    if uniform_national_price:
        for sku_id in skus:
            for k in sku_valid_ks[sku_id]:
                choice_vars[(sku_id, k)] = prob.add_variable(
                    f"y_{sku_id}_{k}", cat="Binary"
                )
            prob += (
                pulp.lpSum(choice_vars[(sku_id, k)] for k in sku_valid_ks[sku_id]) == 1,
                f"one_price_{sku_id}",
            )

    objective_terms = []

    for row in df.itertuples(index=False):
        sku_id = str(row.sku_id)
        region_id = str(row.region_id)
        base_price = float(row.base_price)
        unit_cost = float(row.unit_cost)
        base_demand = float(row.base_demand)
        elasticity = float(row.elasticity)
        valid_ks = sku_valid_ks[sku_id]

        if not uniform_national_price:
            for k in valid_ks:
                choice_vars[(sku_id, region_id, k)] = prob.add_variable(
                    f"x_{sku_id}_{region_id}_{k}", cat="Binary"
                )
            prob += (
                pulp.lpSum(choice_vars[(sku_id, region_id, k)] for k in valid_ks) == 1,
                f"one_price_{sku_id}_{region_id}",
            )

        for k in valid_ks:
            cand_price = sku_prices[(sku_id, k)]
            dem_k = max(base_demand * ((cand_price / base_price) ** elasticity), 0.0)
            expected_demand_lookup[(sku_id, region_id, k)] = dem_k

            u_var = prob.add_variable(f"u_{sku_id}_{region_id}_{k}", lowBound=0.0)
            unit_vars[(sku_id, region_id, k)] = u_var

            bin_var = (
                choice_vars[(sku_id, k)]
                if uniform_national_price
                else choice_vars[(sku_id, region_id, k)]
            )
            # Linearized demand cap: can only sell units at the selected price tier
            prob += u_var <= dem_k * bin_var, f"dem_cap_{sku_id}_{region_id}_{k}"

            unit_margin = cand_price - unit_cost
            objective_terms.append(unit_margin * u_var)

    prob += pulp.lpSum(objective_terms), "Total_Gross_Profit"

    # Global SKU stock constraints
    for sku_id in skus:
        stock_limit = float(sku_stock_limits[sku_id])
        sku_regions = df.loc[df["sku_id"] == sku_id, "region_id"].tolist()
        prob += (
            pulp.lpSum(
                unit_vars[(sku_id, str(r), k)]
                for r in sku_regions
                for k in sku_valid_ks[sku_id]
            )
            <= stock_limit,
            f"stock_limit_{sku_id}",
        )

    # Regional warehouse capacity constraints
    for region_id, cap in region_capacities.items():
        reg_skus = df.loc[df["region_id"] == region_id, "sku_id"].tolist()
        if not reg_skus:
            continue
        prob += (
            pulp.lpSum(
                unit_vars[(str(s), region_id, k)]
                for s in reg_skus
                for k in sku_valid_ks[str(s)]
            )
            <= float(cap),
            f"region_cap_{region_id}",
        )

    solver = pulp.HiGHS(msg=False)
    solve_stats = prob.solve(solver)
    status_name = solve_stats.status.name
    if status_name != "Optimal":
        raise RuntimeError(f"Optimization did not reach Optimal status: {status_name}")

    # Extract optimal plan
    records: list[dict[str, Any]] = []
    for row in df.itertuples(index=False):
        sku_id = str(row.sku_id)
        region_id = str(row.region_id)
        valid_ks = sku_valid_ks[sku_id]

        chosen_k = max(
            valid_ks,
            key=lambda k: float(
                pulp.value(
                    choice_vars[(sku_id, k)]
                    if uniform_national_price
                    else choice_vars[(sku_id, region_id, k)]
                )
                or 0.0
            ),
        )
        opt_price = sku_prices[(sku_id, chosen_k)]
        exp_dem = expected_demand_lookup[(sku_id, region_id, chosen_k)]
        alloc_units = float(pulp.value(unit_vars[(sku_id, region_id, chosen_k)]) or 0.0)
        unit_cost = float(row.unit_cost)
        opt_revenue = opt_price * alloc_units
        opt_profit = (opt_price - unit_cost) * alloc_units
        margin_pct = (opt_price - unit_cost) / opt_price

        records.append(
            {
                "sku_id": sku_id,
                "region_id": region_id,
                "base_price": float(row.base_price),
                "unit_cost": unit_cost,
                "min_margin_pct": float(row.min_margin_pct),
                "elasticity": float(row.elasticity),
                "elasticity_se": float(row.elasticity_se),
                "base_demand": round(float(row.base_demand), 2),
                "price_multiplier": multipliers[chosen_k],
                "optimal_price": opt_price,
                "expected_demand": round(exp_dem, 2),
                "allocated_units": round(alloc_units, 2),
                "optimal_margin_pct": round(margin_pct, 4),
                "optimal_revenue": round(opt_revenue, 2),
                "optimal_profit": round(opt_profit, 2),
            }
        )

    plan_df = pd.DataFrame(records)

    # Compute baseline profit at base_price (respecting SKU stock & region capacity via LP)
    base_prob = pulp.LpProblem("Baseline_Allocation", pulp.LpMaximize)
    base_u: dict[tuple[str, str], pulp.LpVariable] = {}
    for row in df.itertuples(index=False):
        s, r = str(row.sku_id), str(row.region_id)
        base_u[(s, r)] = base_prob.add_variable(
            f"bu_{s}_{r}", lowBound=0.0, upBound=float(row.base_demand)
        )
    base_prob += pulp.lpSum(
        (float(row.base_price) - float(row.unit_cost))
        * base_u[(str(row.sku_id), str(row.region_id))]
        for row in df.itertuples(index=False)
    )
    for sku_id in skus:
        sku_regions = df.loc[df["sku_id"] == sku_id, "region_id"].tolist()
        base_prob += (
            pulp.lpSum(base_u[(sku_id, str(r))] for r in sku_regions)
            <= float(sku_stock_limits[sku_id])
        )
    for region_id, cap in region_capacities.items():
        reg_skus = df.loc[df["region_id"] == region_id, "sku_id"].tolist()
        if reg_skus:
            base_prob += pulp.lpSum(base_u[(str(s), region_id)] for s in reg_skus) <= float(cap)
    base_stats = base_prob.solve(solver)

    baseline_profit = float(base_stats.objective or 0.0)
    baseline_revenue = float(
        sum(
            float(row.base_price)
            * float(pulp.value(base_u[(str(row.sku_id), str(row.region_id))]) or 0.0)
            for row in df.itertuples(index=False)
        )
    )

    opt_total_profit = float(plan_df["optimal_profit"].sum())
    opt_total_revenue = float(plan_df["optimal_revenue"].sum())
    profit_lift_abs = opt_total_profit - baseline_profit
    profit_lift_pct = (profit_lift_abs / baseline_profit) if baseline_profit > 0 else 0.0

    summary = {
        "status": status_name,
        "uniform_national_price": uniform_national_price,
        "n_sku_regions": int(len(plan_df)),
        "total_allocated_units": round(float(plan_df["allocated_units"].sum()), 2),
        "baseline_profit": round(baseline_profit, 2),
        "optimal_profit": round(opt_total_profit, 2),
        "profit_lift_abs": round(profit_lift_abs, 2),
        "profit_lift_pct": round(profit_lift_pct, 4),
        "baseline_revenue": round(baseline_revenue, 2),
        "optimal_revenue": round(opt_total_revenue, 2),
    }
    return plan_df, summary


def run_optimization_pipeline(
    settings: Settings | None = None,
    horizon_days: int | None = None,
    uniform_national_price: bool = False,
    stock_tightness: float = 0.90,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    """Build inputs from trained artifacts, run PuLP MILP + Monte Carlo, and log to MLflow."""
    settings = settings or load_settings()
    h_days = horizon_days or settings.optimization.default_horizon_days
    art_dir = settings.paths.artifacts_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_parquet(settings.paths.processed_dir / "mart_demand_features.parquet")
    features_df["date"] = pd.to_datetime(features_df["date"])
    latest_date = features_df["date"].max()
    latest_df = features_df[features_df["date"] == latest_date].copy()

    # Predict base daily demand at base_price (no promo) using champion model
    model = joblib.load(art_dir / "demand_model.joblib")
    latest_at_base = latest_df.copy()
    latest_at_base["price"] = latest_at_base["base_price"]
    latest_at_base["discount_pct"] = 0.0
    latest_at_base["is_promo"] = 0
    latest_at_base["price_vs_base_ratio"] = 1.0
    latest_at_base["price_vs_competitor_ratio"] = (
        latest_at_base["base_price"] / latest_at_base["competitor_price"]
    )
    daily_pred = np.clip(model.predict(latest_at_base[FEATURE_COLS]), 1.0, None)
    latest_df["base_demand"] = daily_pred * h_days

    elast_df = pd.read_parquet(art_dir / "elasticity_estimates.parquet")
    items_df = latest_df[["sku_id", "region_id", "base_demand"]].merge(
        elast_df[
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

    regions_df = pd.read_parquet(settings.paths.raw_dir / "dim_regions.parquet")
    region_capacities = {
        str(r.region_id): float(r.warehouse_capacity) * h_days
        for r in regions_df.itertuples(index=False)
    }

    # Constrained global stock per SKU to exercise inventory allocation across regions
    sku_stock_limits = {
        str(sku): round(float(grp["base_demand"].sum()) * stock_tightness, 2)
        for sku, grp in items_df.groupby("sku_id")
    }

    plan_df, opt_summary = optimize_pricing_and_inventory(
        items_df=items_df,
        region_capacities=region_capacities,
        sku_stock_limits=sku_stock_limits,
        price_multipliers=settings.optimization.price_multipliers,
        uniform_national_price=uniform_national_price,
    )

    forecast_meta = json.loads((art_dir / "forecast_metadata.json").read_text(encoding="utf-8"))
    mc_summary = run_monte_carlo_simulation(
        plan_df=plan_df,
        residual_rel_std=float(forecast_meta.get("residual_rel_std", 0.15)),
        n_simulations=settings.optimization.monte_carlo_simulations,
        seed=settings.project.seed,
    )

    payload = {
        "horizon_days": h_days,
        "stock_tightness": stock_tightness,
        "optimization_summary": opt_summary,
        "monte_carlo": mc_summary,
        "plan": plan_df.to_dict(orient="records"),
    }

    out_path = art_dir / "optimization_plan.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if enable_mlflow:
        tracking_uri = settings.paths.mlflow_tracking_uri
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            db_rel = tracking_uri.removeprefix("sqlite:///")
            tracking_uri = f"sqlite:///{(PROJECT_ROOT / db_rel).as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("pricing-optimization")

        with mlflow.start_run(run_name=f"milp_uniform_{uniform_national_price}"):
            mlflow.log_params(
                {
                    "horizon_days": h_days,
                    "uniform_national_price": uniform_national_price,
                    "stock_tightness": stock_tightness,
                    "monte_carlo_simulations": settings.optimization.monte_carlo_simulations,
                }
            )
            mlflow.log_metrics(
                {
                    "baseline_profit": opt_summary["baseline_profit"],
                    "optimal_profit": opt_summary["optimal_profit"],
                    "profit_lift_pct": opt_summary["profit_lift_pct"],
                    "mc_profit_p10": mc_summary["profit"]["p10"],
                    "mc_profit_p50": mc_summary["profit"]["p50"],
                    "mc_profit_p90": mc_summary["profit"]["p90"],
                    "mc_prob_beat_baseline": mc_summary["prob_beat_baseline_profit"],
                    "mc_avg_stockout_prob": mc_summary["avg_item_stockout_prob"],
                }
            )
            mlflow.log_artifact(str(out_path))

    logger.info(
        "Optimization %s | Profit: $%.2f vs base $%.2f (+%.2f%%) | MC P50: $%.0f",
        opt_summary["status"],
        opt_summary["optimal_profit"],
        opt_summary["baseline_profit"],
        opt_summary["profit_lift_pct"] * 100.0,
        mc_summary["profit"]["p50"],
    )
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_optimization_pipeline()
    print("\n=== Optimization Summary (PuLP MILP) ===")
    print(json.dumps(res["optimization_summary"], indent=2))
    print("\n=== Monte Carlo Simulation Summary ===")
    print(json.dumps(res["monte_carlo"], indent=2))


if __name__ == "__main__":
    main()
