"""Canonical hand-verifiable forecast metric definitions (V07)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from common.errors import NonFiniteValueError, SchemaValidationError


@dataclass(frozen=True)
class ForecastMetrics:
    """Canonical MAE, RMSE, WAPE, and zero-safe MAPE with explicit sample counts."""

    mae: float
    rmse: float
    wape: float | None
    mape: float | None
    n_total: int
    n_mape_valid: int
    mape_valid_ratio: float
    zero_actual_count: int
    zero_actual_ratio: float


def compute_forecast_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> ForecastMetrics:
    """Compute MAE, RMSE, WAPE, and zero-excluded MAPE with explicit denominator-zero handling.

    Rules (V07):
    - Rejects empty inputs, mismatched shapes, or NaN/Infinity.
    - WAPE = sum(|y_true - y_pred|) / sum(|y_true|); None (N/A) if sum(|y_true|) == 0.
    - MAPE = mean(|y_true - y_pred| / |y_true|) over y_true > 0; None (N/A) if no y_true > 0.
    - Always reports n_total, n_mape_valid, mape_valid_ratio, zero_actual_count, zero_actual_ratio.
    """
    true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()
    if true_arr.size == 0 or pred_arr.size == 0:
        raise SchemaValidationError("Metric inputs must be non-empty")
    if true_arr.shape != pred_arr.shape:
        raise SchemaValidationError(
            f"Metric shape mismatch: y_true={true_arr.shape} vs y_pred={pred_arr.shape}"
        )
    if not (np.all(np.isfinite(true_arr)) and np.all(np.isfinite(pred_arr))):
        raise NonFiniteValueError("Metric inputs contain NaN or Infinity")
    if np.any(true_arr < 0.0) or np.any(pred_arr < 0.0):
        raise SchemaValidationError("Call counts and predictions must be non-negative")

    abs_err = np.abs(true_arr - pred_arr)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((true_arr - pred_arr) ** 2)))

    n_total = int(true_arr.size)
    denom_wape = float(np.sum(np.abs(true_arr)))
    wape: float | None = None if denom_wape == 0.0 else float(np.sum(abs_err) / denom_wape)

    nonzero_mask = true_arr > 0.0
    n_mape_valid = int(np.sum(nonzero_mask))
    zero_actual_count = n_total - n_mape_valid
    mape_valid_ratio = float(n_mape_valid / n_total)
    zero_actual_ratio = float(zero_actual_count / n_total)
    mape: float | None = (
        None
        if n_mape_valid == 0
        else float(np.mean(abs_err[nonzero_mask] / true_arr[nonzero_mask]))
    )

    return ForecastMetrics(
        mae=mae,
        rmse=rmse,
        wape=wape,
        mape=mape,
        n_total=n_total,
        n_mape_valid=n_mape_valid,
        mape_valid_ratio=mape_valid_ratio,
        zero_actual_count=zero_actual_count,
        zero_actual_ratio=zero_actual_ratio,
    )
