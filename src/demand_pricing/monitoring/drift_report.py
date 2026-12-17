"""Generate Evidently 0.7 Data Drift and Regression Performance reports + MLflow logging."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.presets import DataDriftPreset, RegressionPreset

from demand_pricing.config import PROJECT_ROOT, Settings, load_settings
from demand_pricing.forecasting.train_models import FEATURE_COLS
from demand_pricing.forecasting.validation import compute_forecast_metrics

logger = logging.getLogger(__name__)

MONITORED_FEATURES = [
    "price",
    "discount_pct",
    "is_promo",
    "competitor_price",
    "price_vs_base_ratio",
    "price_vs_competitor_ratio",
    "roll_mean_7",
    "roll_mean_28",
    "rolling_stockout_rate_14d",
]


def _extract_drift_summary(
    report_dict: dict[str, Any],
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    simulate_drift: bool,
    html_path: Path,
) -> dict[str, Any]:
    """Parse Evidently 0.7 snapshot dict into a concise API-ready monitoring summary."""
    drifted_count = 0
    drifted_share = 0.0
    drift_threshold = 0.5
    drifted_columns: list[dict[str, Any]] = []

    for metric in report_dict.get("metrics", []):
        m_type = metric.get("config", {}).get("type", "")
        val = metric.get("value")

        if m_type.endswith("DriftedColumnsCount") and isinstance(val, dict):
            drifted_count = int(val.get("count", 0))
            drifted_share = round(float(val.get("share", 0.0)), 4)
            drift_threshold = float(metric.get("config", {}).get("drift_share", 0.5))
        elif m_type.endswith("ValueDrift"):
            col_name = metric.get("config", {}).get("column")
            threshold = float(metric.get("config", {}).get("threshold", 0.05))
            if isinstance(val, (int, float)) and col_name:
                # For p-value based tests (KS, Z, Chi2) lower than threshold indicates drift;
                # for distance metrics (Wasserstein) >= threshold indicates drift.
                method = str(metric.get("config", {}).get("method", "")).lower()
                is_distance = any(
                    k in method for k in ("wasserstein", "jensen", "psi", "distance")
                )
                is_drifted = (val >= threshold) if is_distance else (val < threshold)
                if is_drifted:
                    drifted_columns.append(
                        {
                            "column": col_name,
                            "score": round(float(val), 6),
                            "method": method or "default",
                        }
                    )

    ref_metrics = compute_forecast_metrics(ref_df["units_sold"], ref_df["prediction"])
    cur_metrics = compute_forecast_metrics(cur_df["units_sold"], cur_df["prediction"])

    return {
        "simulate_drift": simulate_drift,
        "dataset_drift_detected": bool(drifted_share >= drift_threshold),
        "drifted_columns_count": drifted_count,
        "drifted_columns_share": drifted_share,
        "drift_share_threshold": drift_threshold,
        "drifted_columns": drifted_columns,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(cur_df)),
        "reference_metrics": ref_metrics,
        "current_metrics": cur_metrics,
        "wape_delta": round(cur_metrics["wape"] - ref_metrics["wape"], 6),
        "report_html_path": str(html_path),
    }


def _apply_synthetic_drift(df: pd.DataFrame) -> pd.DataFrame:
    """Inject a controlled market shock (price hike + demand shift) to test drift detection."""
    shifted = df.copy()
    shifted["price"] = shifted["price"] * 1.25
    shifted["price_vs_base_ratio"] = shifted["price_vs_base_ratio"] * 1.25
    shifted["competitor_price"] = shifted["competitor_price"] * 0.85
    shifted["price_vs_competitor_ratio"] = shifted["price"] / shifted["competitor_price"]
    shifted["units_sold"] = np.maximum(np.round(shifted["units_sold"] * 0.65), 1.0)
    return shifted


def generate_drift_report(
    settings: Settings | None = None,
    features_path: Path | None = None,
    model_path: Path | None = None,
    reports_dir: Path | None = None,
    simulate_drift: bool = False,
    enable_mlflow: bool = True,
) -> dict[str, Any]:
    """Build Evidently Data Drift & Regression Performance report for reference vs current."""
    settings = settings or load_settings()
    feat_file = Path(
        features_path or (settings.paths.processed_dir / "mart_demand_features.parquet")
    )
    mdl_file = Path(model_path or (settings.paths.artifacts_dir / "demand_model.joblib"))
    out_dir = Path(reports_dir or settings.paths.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(feat_file)
    df["date"] = pd.to_datetime(df["date"])
    max_date = df["date"].max()

    cur_days = settings.monitoring.current_days
    ref_days = settings.monitoring.reference_days

    cur_start = max_date - timedelta(days=cur_days - 1)
    ref_end = cur_start - timedelta(days=1)
    ref_start = ref_end - timedelta(days=ref_days - 1)

    ref_df = df[(df["date"] >= ref_start) & (df["date"] <= ref_end)].copy()
    cur_df = df[df["date"] >= cur_start].copy()

    if simulate_drift:
        cur_df = _apply_synthetic_drift(cur_df)

    model = joblib.load(mdl_file)
    ref_df["prediction"] = np.clip(model.predict(ref_df[FEATURE_COLS]), 0.0, None)
    cur_df["prediction"] = np.clip(model.predict(cur_df[FEATURE_COLS]), 0.0, None)

    eval_cols = [*MONITORED_FEATURES, "units_sold", "prediction"]
    data_def = DataDefinition(
        regression=[Regression(target="units_sold", prediction="prediction")]
    )
    ref_ds = Dataset.from_pandas(ref_df[eval_cols], data_definition=data_def)
    cur_ds = Dataset.from_pandas(cur_df[eval_cols], data_definition=data_def)

    report = Report(metrics=[DataDriftPreset(), RegressionPreset()])
    snapshot = report.run(current_data=cur_ds, reference_data=ref_ds)

    suffix = "_simulated_drift" if simulate_drift else ""
    html_path = out_dir / f"drift_report{suffix}.html"
    raw_json_path = out_dir / f"drift_report_raw{suffix}.json"
    summary_path = out_dir / f"drift_summary{suffix}.json"

    snapshot.save_html(str(html_path))
    snapshot.save_json(str(raw_json_path))

    summary = _extract_drift_summary(
        report_dict=snapshot.dict(),
        ref_df=ref_df,
        cur_df=cur_df,
        simulate_drift=simulate_drift,
        html_path=html_path,
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if enable_mlflow:
        tracking_uri = settings.paths.mlflow_tracking_uri
        if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
            db_rel = tracking_uri.removeprefix("sqlite:///")
            tracking_uri = f"sqlite:///{(PROJECT_ROOT / db_rel).as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("model-monitoring")

        run_name = "evidently_simulated_drift" if simulate_drift else "evidently_latest_window"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(
                {
                    "reference_days": ref_days,
                    "current_days": cur_days,
                    "simulate_drift": simulate_drift,
                }
            )
            mlflow.log_metrics(
                {
                    "drifted_columns_count": float(summary["drifted_columns_count"]),
                    "drifted_columns_share": float(summary["drifted_columns_share"]),
                    "reference_wape": float(summary["reference_metrics"]["wape"]),
                    "current_wape": float(summary["current_metrics"]["wape"]),
                    "wape_delta": float(summary["wape_delta"]),
                }
            )
            mlflow.log_artifact(str(html_path))
            mlflow.log_artifact(str(summary_path))

    logger.info(
        "Evidently report (simulate_drift=%s) | drifted=%d (%.1f%%) | WAPE ref=%.4f -> cur=%.4f",
        simulate_drift,
        summary["drifted_columns_count"],
        summary["drifted_columns_share"] * 100.0,
        summary["reference_metrics"]["wape"],
        summary["current_metrics"]["wape"],
    )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    normal_summary = generate_drift_report(simulate_drift=False)
    print("\n=== Evidently Monitoring Summary (Latest Window) ===")
    print(json.dumps(normal_summary, indent=2))


if __name__ == "__main__":
    main()
