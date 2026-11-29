"""Chronological 12w/3w/3w splitting with strict 30-min target boundary exclusion (V04)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from common.errors import SchemaValidationError
from common.features import (
    FEATURE_NAMES,
    FORECAST_HORIZON_STEPS,
    HISTORY_WINDOW_STEPS,
    NUM_ZONES,
    validate_feature_tensor,
)


@dataclass(frozen=True)
class SplitBoundaries:
    """Half-open bin index boundaries [start, end) for train, val, and test splits."""

    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


@dataclass(frozen=True)
class WindowedSplitArrays:
    """Windowed [B, 24, 120] input tensors, [B, 6, 9] targets, and issued_at strings."""

    X_train: np.ndarray
    y_train: np.ndarray
    issued_at_train: list[str]
    X_val: np.ndarray
    y_val: np.ndarray
    issued_at_val: list[str]
    X_test: np.ndarray
    y_test: np.ndarray
    issued_at_test: list[str]
    excluded_boundary_anchors: list[int]


def compute_chronological_splits(
    num_bins: int,
    *,
    step_s: int = 300,
    train_weeks: int = 12,
    val_weeks: int = 3,
    test_weeks: int = 3,
) -> SplitBoundaries:
    """Compute exact 12w/3w/3w bin boundaries (or proportional fallback for shorter smoke runs)."""
    bins_per_week = (7 * 86400) // step_s
    req_bins = (train_weeks + val_weeks + test_weeks) * bins_per_week
    if num_bins == req_bins:
        tr_end = train_weeks * bins_per_week
        va_end = tr_end + val_weeks * bins_per_week
        te_end = num_bins
        return SplitBoundaries(0, tr_end, tr_end, va_end, va_end, te_end)

    if num_bins < HISTORY_WINDOW_STEPS + FORECAST_HORIZON_STEPS + 6:
        raise SchemaValidationError(
            f"Need at least {HISTORY_WINDOW_STEPS + FORECAST_HORIZON_STEPS + 6} bins, "
            f"got {num_bins}"
        )
    total_w = float(train_weeks + val_weeks + test_weeks)
    tr_end = int(round(num_bins * (train_weeks / total_w)))
    va_end = int(round(num_bins * ((train_weeks + val_weeks) / total_w)))
    tr_end = max(HISTORY_WINDOW_STEPS + FORECAST_HORIZON_STEPS, tr_end)
    va_end = max(tr_end + FORECAST_HORIZON_STEPS + 1, va_end)
    va_end = min(va_end, num_bins - FORECAST_HORIZON_STEPS - 1)
    return SplitBoundaries(0, tr_end, tr_end, va_end, va_end, num_bins)


def _gather_windows(
    features_2d: np.ndarray,
    targets_2d: np.ndarray,
    anchors: list[int],
    bin_ends: list[str],
    history_steps: int,
    horizon_steps: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not anchors:
        return (
            np.empty((0, history_steps, features_2d.shape[1]), dtype=np.float32),
            np.empty((0, horizon_steps, NUM_ZONES), dtype=np.float32),
            [],
        )
    x_list = [features_2d[idx - history_steps + 1 : idx + 1] for idx in anchors]
    y_list = [targets_2d[idx + 1 : idx + 1 + horizon_steps] for idx in anchors]
    x_arr = np.stack(x_list, axis=0).astype(np.float32)
    y_arr = np.stack(y_list, axis=0).astype(np.float32)
    validate_feature_tensor(x_arr, expected_batch_size=len(anchors))
    issued = [bin_ends[idx] for idx in anchors]
    return x_arr, y_arr, issued


def build_windowed_splits(
    features_2d: np.ndarray,
    targets_2d: np.ndarray,
    axis_df: pd.DataFrame,
    splits: SplitBoundaries,
    *,
    history_steps: int = HISTORY_WINDOW_STEPS,
    horizon_steps: int = FORECAST_HORIZON_STEPS,
) -> WindowedSplitArrays:
    """Slice [B, 24, 120] windows and [B, 6, 9] targets, excluding cross-boundary 30m targets."""
    num_bins = len(axis_df)
    if features_2d.shape != (num_bins, len(FEATURE_NAMES)):
        raise SchemaValidationError(f"Unexpected features shape {features_2d.shape}")
    if targets_2d.shape != (num_bins, NUM_ZONES):
        raise SchemaValidationError(f"Unexpected targets shape {targets_2d.shape}")

    bin_ends = axis_df["bin_end"].astype(str).tolist()
    train_anchors: list[int] = []
    val_anchors: list[int] = []
    test_anchors: list[int] = []
    excluded: list[int] = []

    for idx in range(history_steps - 1, num_bins - horizon_steps):
        target_first = idx + 1
        target_last_excl = idx + 1 + horizon_steps  # half-open [target_first, target_last_excl)

        if idx < splits.train_end and target_last_excl <= splits.train_end:
            train_anchors.append(idx)
        elif target_first >= splits.val_start and target_last_excl <= splits.val_end:
            val_anchors.append(idx)
        elif target_first >= splits.test_start and target_last_excl <= splits.test_end:
            test_anchors.append(idx)
        else:
            # Target horizon [idx+1, idx+6] crosses a split boundary -> strictly excluded!
            excluded.append(idx)

    x_tr, y_tr, i_tr = _gather_windows(
        features_2d, targets_2d, train_anchors, bin_ends, history_steps, horizon_steps
    )
    x_va, y_va, i_va = _gather_windows(
        features_2d, targets_2d, val_anchors, bin_ends, history_steps, horizon_steps
    )
    x_te, y_te, i_te = _gather_windows(
        features_2d, targets_2d, test_anchors, bin_ends, history_steps, horizon_steps
    )
    return WindowedSplitArrays(
        X_train=x_tr,
        y_train=y_tr,
        issued_at_train=i_tr,
        X_val=x_va,
        y_val=y_va,
        issued_at_val=i_va,
        X_test=x_te,
        y_test=y_te,
        issued_at_test=i_te,
        excluded_boundary_anchors=excluded,
    )
