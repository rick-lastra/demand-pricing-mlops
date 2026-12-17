"""Log-log price elasticity estimation per SKU using statsmodels OLS (HC3 robust SE)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from demand_pricing.config import PROJECT_ROOT, Settings, load_settings

logger = logging.getLogger(__name__)

ELASTICITY_FORMULA = (
    "log_units ~ log_price + log_competitor_price + is_promo "
    "+ C(region_id) + C(day_of_week) + C(month) + days_since_start"
)


def estimate_sku_elasticity(
    sku_df: pd.DataFrame,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Fit a log-log OLS model with HC3 robust standard errors for a single SKU."""
    model = smf.ols(formula=ELASTICITY_FORMULA, data=sku_df)
    fit = model.fit(cov_type="HC3")

    alpha = 1.0 - confidence_level
    ci = fit.conf_int(alpha=alpha)

    beta_price = float(fit.params["log_price"])
    se_price = float(fit.bse["log_price"])
    p_val_price = float(fit.pvalues["log_price"])
    ci_low = float(ci.loc["log_price", 0])
    ci_high = float(ci.loc["log_price", 1])

    beta_comp = float(fit.params.get("log_competitor_price", np.nan))
    beta_promo = float(fit.params.get("is_promo", np.nan))
    true_elast = float(sku_df["true_elasticity"].iloc[0])

    return {
        "sku_id": str(sku_df["sku_id"].iloc[0]),
        "category": str(sku_df["category"].iloc[0]),
        "base_price": float(sku_df["base_price"].iloc[0]),
        "unit_cost": float(sku_df["unit_cost"].iloc[0]),
        "min_margin_pct": float(sku_df["min_margin_pct"].iloc[0]),
        "n_obs": int(len(sku_df)),
        "estimated_elasticity": round(beta_price, 4),
        "std_error": round(se_price, 4),
        "ci_lower": round(ci_low, 4),
        "ci_upper": round(ci_high, 4),
        "p_value": round(p_val_price, 6),
        "cross_price_elasticity": round(beta_comp, 4),
        "promo_effect_log": round(beta_promo, 4),
        "r_squared": round(float(fit.rsquared), 4),
        "true_elasticity": round(true_elast, 4),
        "abs_error": round(abs(beta_price - true_elast), 4),
        "true_in_ci95": bool(ci_low <= true_elast <= ci_high),
    }


def run_elasticity_estimation(
    settings: Settings | None = None,
    dataset_path: Path | None = None,
    artifacts_dir: Path | None = None,
    enable_mlflow: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Estimate price elasticity across all SKUs, persist artifacts, and log to MLflow."""
    settings = settings or load_settings()
    default_data = settings.paths.processed_dir / "mart_elasticity_dataset.parquet"
    data_file = Path(dataset_path or default_data)
    art_dir = Path(artifacts_dir or settings.paths.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_file)
    min_obs = settings.elasticity.min_observations_per_sku
    conf_level = settings.elasticity.confidence_level

    results: list[dict[str, Any]] = []
    for sku_id, sku_df in df.groupby("sku_id", sort=True):
        if len(sku_df) < min_obs:
            logger.warning("Skipping %s: only %d observations (< %d)", sku_id, len(sku_df), min_obs)
            continue
        results.append(estimate_sku_elasticity(sku_df, confidence_level=conf_level))

    res_df = pd.DataFrame(results).sort_values("sku_id").reset_index(drop=True)

    summary = {
        "n_skus_estimated": int(len(res_df)),
        "mean_estimated_elasticity": round(float(res_df["estimated_elasticity"].mean()), 4),
        "mean_abs_error_vs_true": round(float(res_df["abs_error"].mean()), 4),
        "mean_r_squared": round(float(res_df["r_squared"].mean()), 4),
        "mean_cross_price_elasticity": round(float(res_df["cross_price_elasticity"].mean()), 4),
        "pct_significant_negative": round(
            float(((res_df["estimated_elasticity"] < 0) & (res_df["p_value"] < 0.05)).mean()),
            4,
        ),
        "ci95_coverage_rate": round(float(res_df["true_in_ci95"].mean()), 4),
    }

    parquet_out = art_dir / "elasticity_estimates.parquet"
    json_out = art_dir / "elasticity_estimates.json"
    res_df.to_parquet(parquet_out, index=False)
    payload = {
        "summary": summary,
        "by_sku": res_df.to_dict(orient="records"),
    }
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if enable_mlflow:
        tracking_uri = settings.paths.mlflow_tracking_uri
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            db_rel = tracking_uri.removeprefix("sqlite:///")
            tracking_uri = f"sqlite:///{(PROJECT_ROOT / db_rel).as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("price-elasticity")

        with mlflow.start_run(run_name="log_log_ols_hc3"):
            mlflow.log_params(
                {
                    "formula": ELASTICITY_FORMULA,
                    "cov_type": "HC3",
                    "exclude_stockouts": settings.elasticity.exclude_stockouts,
                    "confidence_level": conf_level,
                }
            )
            mlflow.log_metrics(summary)
            mlflow.log_artifact(str(json_out))
            mlflow.log_artifact(str(parquet_out))

    logger.info(
        "Estimated elasticity for %d SKUs | MAE vs true=%.4f | Mean R2=%.4f | Sig Neg=%.1f%%",
        summary["n_skus_estimated"],
        summary["mean_abs_error_vs_true"],
        summary["mean_r_squared"],
        summary["pct_significant_negative"] * 100.0,
    )
    return res_df, summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res_df, summary = run_elasticity_estimation()
    print("\n=== Price Elasticity Estimates (Log-Log OLS, HC3 Robust SE) ===")
    cols = [
        "sku_id",
        "category",
        "estimated_elasticity",
        "true_elasticity",
        "std_error",
        "p_value",
        "r_squared",
        "true_in_ci95",
    ]
    print(res_df[cols].to_string(index=False))
    print("\nSummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
