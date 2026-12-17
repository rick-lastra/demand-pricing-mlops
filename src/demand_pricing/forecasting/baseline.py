"""Seasonal naive baseline forecaster for walk-forward benchmarking."""

from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalBaselineModel:
    """Predicts demand using the 4-week same-day-of-week historical average.

    Falls back to `lag_units_7` and then `roll_mean_7` if needed.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> SeasonalBaselineModel:
        """No-op fit for sklearn-compatible interface."""
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return non-negative baseline demand predictions."""
        preds = (
            X["same_dow_mean_4w"]
            .fillna(X["lag_units_7"])
            .fillna(X["roll_mean_7"])
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        return np.clip(preds, 0.0, None)
