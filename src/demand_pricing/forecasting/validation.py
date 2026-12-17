"""Walk-forward temporal validation splits and retail forecasting metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardSplit:
    """Single expanding-window temporal split."""

    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def generate_walk_forward_splits(
    dates: pd.Series | pd.DatetimeIndex,
    n_splits: int = 4,
    horizon_days: int = 14,
    min_train_days: int = 365,
) -> list[WalkForwardSplit]:
    """Build non-overlapping expanding-window walk-forward splits anchored at max(date).

    Each fold trains strictly on dates <= train_end and validates on
    [val_start, val_end] of length `horizon_days`, with zero temporal overlap.
    """
    unique_dates = pd.DatetimeIndex(pd.to_datetime(dates).unique()).sort_values()
    if len(unique_dates) == 0:
        raise ValueError("Cannot generate splits from empty dates.")

    min_date = unique_dates[0]
    max_date = unique_dates[-1]
    total_val_days = n_splits * horizon_days
    required_days = min_train_days + total_val_days

    available_days = (max_date - min_date).days + 1
    if available_days < required_days:
        raise ValueError(
            f"Not enough date history ({available_days} days) for "
            f"min_train_days={min_train_days} + {n_splits}x{horizon_days} validation days."
        )

    splits: list[WalkForwardSplit] = []
    # Anchor the last validation fold to end on max_date
    first_val_start = max_date - timedelta(days=total_val_days - 1)

    for fold_idx in range(n_splits):
        val_start = first_val_start + timedelta(days=fold_idx * horizon_days)
        val_end = val_start + timedelta(days=horizon_days - 1)
        train_end = val_start - timedelta(days=1)
        splits.append(
            WalkForwardSplit(
                fold=fold_idx + 1,
                train_start=min_date,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
            )
        )

    return splits


def compute_forecast_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute retail demand forecasting metrics: WAPE, MAE, RMSE, and Bias."""
    actual = np.asarray(y_true, dtype=float)
    pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    errors = pred - actual
    abs_errors = np.abs(errors)
    total_actual = float(np.sum(np.abs(actual)))

    wape = float(np.sum(abs_errors) / total_actual) if total_actual > 0 else 0.0
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors**2)))
    bias = float(np.sum(errors) / total_actual) if total_actual > 0 else 0.0

    return {
        "wape": round(wape, 6),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "bias": round(bias, 6),
    }
