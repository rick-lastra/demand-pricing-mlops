"""Walk-forward training & comparison of Seasonal Baseline, LightGBM, and XGBoost with MLflow."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

from demand_pricing.config import PROJECT_ROOT, Settings, load_settings
from demand_pricing.forecasting.baseline import SeasonalBaselineModel
from demand_pricing.forecasting.validation import (
    WalkForwardSplit,
    compute_forecast_metrics,
    generate_walk_forward_splits,
)

logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = ["sku_id", "region_id", "category"]
NUMERIC_FEATURES = [
    "price",
    "discount_pct",
    "is_promo",
    "competitor_price",
    "base_price",
    "unit_cost",
    "day_of_week",
    "month",
    "is_weekend",
    "sin_doy",
    "cos_doy",
    "days_since_start",
    "lag_units_1",
    "lag_units_7",
    "lag_units_14",
    "lag_units_28",
    "same_dow_mean_4w",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "roll_mean_28",
    "roll_max_28",
    "rolling_stockout_rate_14d",
    "price_vs_base_ratio",
    "price_vs_competitor_ratio",
    "price_change_7d",
    "rolling_promo_rate_14d",
]
FEATURE_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_model_pipeline(model_name: str, settings: Settings) -> Any:
    """Instantiate a model or sklearn Pipeline for the requested algorithm."""
    if model_name == "seasonal_baseline":
        return SeasonalBaselineModel()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    if model_name == "lightgbm":
        estimator = LGBMRegressor(**settings.forecasting.lightgbm)
    elif model_name == "xgboost":
        estimator = XGBRegressor(**settings.forecasting.xgboost)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def evaluate_model_walk_forward(
    df: pd.DataFrame,
    splits: list[WalkForwardSplit],
    model_name: str,
    settings: Settings,
) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
    """Run expanding-window walk-forward CV and return summary, fold details, and residuals."""
    target_col = settings.forecasting.target_col
    fold_results: list[dict[str, Any]] = []
    all_residuals: list[np.ndarray] = []

    for split in splits:
        train_mask = df["date"] <= split.train_end
        val_mask = (df["date"] >= split.val_start) & (df["date"] <= split.val_end)

        X_train = df.loc[train_mask, FEATURE_COLS]
        y_train = df.loc[train_mask, target_col]
        X_val = df.loc[val_mask, FEATURE_COLS]
        y_val = df.loc[val_mask, target_col]

        model = build_model_pipeline(model_name, settings)
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_val), 0.0, None)

        metrics = compute_forecast_metrics(y_val, preds)
        all_residuals.append(y_val.to_numpy(dtype=float) - preds)
        fold_results.append(
            {
                "fold": split.fold,
                "train_rows": int(train_mask.sum()),
                "val_rows": int(val_mask.sum()),
                "val_start": split.val_start.strftime("%Y-%m-%d"),
                "val_end": split.val_end.strftime("%Y-%m-%d"),
                **metrics,
            }
        )

    summary = {
        metric: round(float(np.mean([f[metric] for f in fold_results])), 6)
        for metric in ("wape", "mae", "rmse", "bias")
    }
    residuals = np.concatenate(all_residuals)
    return summary, fold_results, residuals


def _extract_feature_importance(pipeline: Pipeline) -> dict[str, float]:
    """Return sorted feature importance dictionary from a fitted tree pipeline."""
    estimator = pipeline.named_steps["model"]
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        return {}
    pairs = sorted(
        zip(FEATURE_COLS, [float(v) for v in importances], strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    return {k: round(v, 4) for k, v in pairs}


def train_and_compare_models(
    settings: Settings | None = None,
    features_path: Path | None = None,
    artifacts_dir: Path | None = None,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    """Train Seasonal Baseline, LightGBM, and XGBoost with walk-forward CV and log to MLflow."""
    settings = settings or load_settings()
    default_feat = settings.paths.processed_dir / "mart_demand_features.parquet"
    feat_file = Path(features_path or default_feat)
    art_dir = Path(artifacts_dir or settings.paths.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(feat_file)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "sku_id", "region_id"]).reset_index(drop=True)

    splits = generate_walk_forward_splits(
        dates=df["date"],
        n_splits=settings.forecasting.n_splits,
        horizon_days=settings.forecasting.horizon_days,
        min_train_days=settings.forecasting.min_train_days,
    )

    if enable_mlflow:
        tracking_uri = settings.paths.mlflow_tracking_uri
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            db_rel = tracking_uri.removeprefix("sqlite:///")
            tracking_uri = f"sqlite:///{(PROJECT_ROOT / db_rel).as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("demand-forecasting")

    comparison: dict[str, Any] = {}
    residuals_by_model: dict[str, np.ndarray] = {}

    for model_name in ("seasonal_baseline", "lightgbm", "xgboost"):
        logger.info("Evaluating model: %s (%d walk-forward folds)", model_name, len(splits))
        summary, fold_results, residuals = evaluate_model_walk_forward(
            df=df,
            splits=splits,
            model_name=model_name,
            settings=settings,
        )
        comparison[model_name] = {"summary": summary, "folds": fold_results}
        residuals_by_model[model_name] = residuals

        logger.info(
            "%s -> mean WAPE=%.4f | MAE=%.3f | RMSE=%.3f | Bias=%.4f",
            model_name,
            summary["wape"],
            summary["mae"],
            summary["rmse"],
            summary["bias"],
        )

        if enable_mlflow:
            with mlflow.start_run(run_name=model_name):
                mlflow.log_params(
                    {
                        "model_name": model_name,
                        "n_splits": settings.forecasting.n_splits,
                        "horizon_days": settings.forecasting.horizon_days,
                        "min_train_days": settings.forecasting.min_train_days,
                        "n_features": len(FEATURE_COLS),
                    }
                )
                if model_name == "lightgbm":
                    lgbm_params = {f"lgbm_{k}": v for k, v in settings.forecasting.lightgbm.items()}
                    mlflow.log_params(lgbm_params)
                elif model_name == "xgboost":
                    xgb_params = {f"xgb_{k}": v for k, v in settings.forecasting.xgboost.items()}
                    mlflow.log_params(xgb_params)

                mlflow.log_metrics({f"mean_{k}": v for k, v in summary.items()})
                for fold in fold_results:
                    f_num = fold["fold"]
                    mlflow.log_metric("fold_wape", fold["wape"], step=f_num)
                    mlflow.log_metric("fold_mae", fold["mae"], step=f_num)
                    mlflow.log_metric("fold_rmse", fold["rmse"], step=f_num)

    # Select champion model by lowest mean WAPE among ML models (or overall)
    champion_name = min(comparison.keys(), key=lambda m: comparison[m]["summary"]["wape"])
    champion_wape = comparison[champion_name]["summary"]["wape"]
    logger.info("Champion model selected: %s (WAPE=%.4f)", champion_name, champion_wape)

    # Refit champion on 100% of available feature history for serving & optimization
    champion_model = build_model_pipeline(champion_name, settings)
    champion_model.fit(df[FEATURE_COLS], df[settings.forecasting.target_col])

    model_path = art_dir / "demand_model.joblib"
    joblib.dump(champion_model, model_path)

    feature_importance = (
        _extract_feature_importance(champion_model)
        if isinstance(champion_model, Pipeline)
        else {}
    )

    champ_residuals = residuals_by_model[champion_name]
    residual_rel_std = float(
        np.std(champ_residuals) / max(float(df[settings.forecasting.target_col].mean()), 1.0)
    )

    metadata = {
        "champion_model": champion_name,
        "feature_cols": FEATURE_COLS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "comparison": {k: v["summary"] for k, v in comparison.items()},
        "folds": {k: v["folds"] for k, v in comparison.items()},
        "residual_std": round(float(np.std(champ_residuals)), 4),
        "residual_rel_std": round(residual_rel_std, 4),
        "top_features": dict(list(feature_importance.items())[:10]),
        "train_rows": int(len(df)),
        "train_date_max": df["date"].max().strftime("%Y-%m-%d"),
    }

    metadata_path = art_dir / "forecast_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if enable_mlflow:
        with mlflow.start_run(run_name=f"champion_{champion_name}"):
            mlflow.log_param("champion_model", champion_name)
            champ_metrics = {
                f"champion_{k}": v for k, v in comparison[champion_name]["summary"].items()
            }
            mlflow.log_metrics(champ_metrics)
            mlflow.log_artifact(str(metadata_path))
            mlflow.log_artifact(str(model_path))

    return metadata


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    result = train_and_compare_models()
    print("\n=== Walk-Forward Model Comparison (Mean across folds) ===")
    for model_name, metrics in result["comparison"].items():
        marker = " <-- CHAMPION" if model_name == result["champion_model"] else ""
        print(
            f"  {model_name:18s} | WAPE={metrics['wape']:.4f} | "
            f"MAE={metrics['mae']:.3f} | RMSE={metrics['rmse']:.3f} | "
            f"Bias={metrics['bias']:+.4f}{marker}"
        )


if __name__ == "__main__":
    main()
