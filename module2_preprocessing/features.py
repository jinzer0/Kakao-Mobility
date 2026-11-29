"""Causal feature matrix construction matching common.features ([T, 120], float32)."""

from __future__ import annotations

import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common.features import (
    FEATURE_NAMES,
    NUM_FEATURES,
    NUM_ZONES,
    PER_ZONE_FEATURE_BASES,
)
from common.spatial import SpatialTransformer
from module2_preprocessing.external import AlignedExternalArrays, impute_calls_backward_only
from module2_preprocessing.spatial import zone_adjacency_matrix


def _causal_lag(series: np.ndarray, lag: int) -> np.ndarray:
    """Compute strictly backward lag [T, Z] with causal warmup (never touches future t' > t)."""
    t_len, n_zones = series.shape
    out = np.empty((t_len, n_zones), dtype=np.float64)
    if t_len == 0:
        return out
    if lag <= 0:
        out[:] = series
        return out
    if t_len > lag:
        out[lag:] = series[:-lag]
    warmup = min(lag, t_len)
    if lag >= 2016:
        # Diurnal-phase causal fallback using earlier bins within [0, t]
        for t in range(warmup):
            out[t] = series[t % 288]
    else:
        out[:warmup] = series[0]
    return out


def _causal_rolling_mean(series: np.ndarray, window: int) -> np.ndarray:
    """Strictly backward rolling mean over [t - window + 1, ..., t], excluding future bins."""
    t_len, n_zones = series.shape
    out = np.empty((t_len, n_zones), dtype=np.float64)
    if t_len == 0:
        return out
    csum = np.cumsum(series, axis=0)
    for t in range(t_len):
        lo = max(0, t - window + 1)
        total = csum[t] - (csum[lo - 1] if lo > 0 else 0.0)
        out[t] = total / float(t - lo + 1)
    return out


def build_feature_matrix(
    axis_df: pd.DataFrame,
    calls_counts_raw: np.ndarray,
    calls_missing: np.ndarray,
    external: AlignedExternalArrays,
    *,
    tf: SpatialTransformer,
    holidays: set[str] | None = None,
    fallback_medians: dict[str, float] | None = None,
    feature_tz: ZoneInfo | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct raw (unscaled) [T, 120] feature matrix and [T, 9] clean target array.

    Note:
    - Any leading NaN in calls_counts/temp_c/precip_mm/traffic_congestion_idx (at bin 0 before any
      prior valid record) is filled using `fallback_medians` (fit on Train ONLY) or causal defaults
      (0.0 for calls/precip, 10.0 for temp, 0.3 for traffic) without touching future bins.
    - Returns (features_2d [T, 120] float32, targets_2d [T, 9] float32).
    """
    num_bins = len(axis_df)
    if calls_counts_raw.shape != (num_bins, NUM_ZONES):
        raise ValueError(
            f"calls_counts_raw shape {calls_counts_raw.shape} != ({num_bins}, {NUM_ZONES})"
        )

    calls_imputed = impute_calls_backward_only(calls_counts_raw)
    med = fallback_medians or {}

    # Fill any leading NaNs deterministically without future leakage
    for z in range(NUM_ZONES):
        col = calls_imputed[:, z]
        if np.any(~np.isfinite(col)):
            fill_val = float(med.get(f"calls_zone_{z}", 0.0))
            col = np.where(np.isfinite(col), col, fill_val)
            calls_imputed[:, z] = col

    temp_c = external.temp_c.copy()
    if np.any(~np.isfinite(temp_c)):
        temp_c = np.where(np.isfinite(temp_c), temp_c, float(med.get("temp_c", 10.0)))

    precip_mm = external.precip_mm.copy()
    if np.any(~np.isfinite(precip_mm)):
        precip_mm = np.where(np.isfinite(precip_mm), precip_mm, float(med.get("precip_mm", 0.0)))

    traffic_idx = external.traffic_congestion_idx.copy()
    if np.any(~np.isfinite(traffic_idx)):
        traffic_idx = np.where(
            np.isfinite(traffic_idx),
            traffic_idx,
            float(med.get("traffic_congestion_idx", 0.3)),
        )

    lag_1 = _causal_lag(calls_imputed, 1)
    lag_3 = _causal_lag(calls_imputed, 3)
    lag_6 = _causal_lag(calls_imputed, 6)
    lag_12 = _causal_lag(calls_imputed, 12)
    lag_288 = _causal_lag(calls_imputed, 288)
    lag_2016 = _causal_lag(calls_imputed, 2016)
    ma_6 = _causal_rolling_mean(calls_imputed, 6)
    ma_12 = _causal_rolling_mean(calls_imputed, 12)

    adj = zone_adjacency_matrix(tf).astype(np.float64)
    neighbor_mean = calls_imputed @ adj.T  # [T, 9]

    # Pre-allocate exact [T, 120] matrix matching FEATURE_NAMES
    feat = np.empty((num_bins, NUM_FEATURES), dtype=np.float32)
    n_per_zone = len(PER_ZONE_FEATURE_BASES)
    for z in range(NUM_ZONES):
        base_col = z * n_per_zone
        feat[:, base_col + 0] = calls_imputed[:, z].astype(np.float32)
        feat[:, base_col + 1] = calls_missing[:, z].astype(np.float32)
        feat[:, base_col + 2] = lag_1[:, z].astype(np.float32)
        feat[:, base_col + 3] = lag_3[:, z].astype(np.float32)
        feat[:, base_col + 4] = lag_6[:, z].astype(np.float32)
        feat[:, base_col + 5] = lag_12[:, z].astype(np.float32)
        feat[:, base_col + 6] = lag_288[:, z].astype(np.float32)
        feat[:, base_col + 7] = lag_2016[:, z].astype(np.float32)
        feat[:, base_col + 8] = ma_6[:, z].astype(np.float32)
        feat[:, base_col + 9] = ma_12[:, z].astype(np.float32)
        feat[:, base_col + 10] = neighbor_mean[:, z].astype(np.float32)
        feat[:, base_col + 11] = external.event_intensity[:, z].astype(np.float32)

    holiday_set = holidays or set()
    raw_dts = axis_df["bin_start_dt"].tolist()
    dts = [dt.astimezone(feature_tz) for dt in raw_dts] if feature_tz is not None else raw_dts
    hours = np.array([dt.hour + dt.minute / 60.0 for dt in dts], dtype=np.float64)
    dows = np.array([dt.weekday() for dt in dts], dtype=np.float64)
    is_weekend = (dows >= 5.0).astype(np.float32)
    is_holiday = np.array(
        [1.0 if dt.date().isoformat() in holiday_set else 0.0 for dt in dts], dtype=np.float32
    )

    g_off = NUM_ZONES * n_per_zone
    assert FEATURE_NAMES[g_off] == "hour_sin"
    feat[:, g_off + 0] = np.sin(2.0 * math.pi * hours / 24.0).astype(np.float32)
    feat[:, g_off + 1] = np.cos(2.0 * math.pi * hours / 24.0).astype(np.float32)
    feat[:, g_off + 2] = np.sin(2.0 * math.pi * dows / 7.0).astype(np.float32)
    feat[:, g_off + 3] = np.cos(2.0 * math.pi * dows / 7.0).astype(np.float32)
    feat[:, g_off + 4] = is_weekend
    feat[:, g_off + 5] = is_holiday
    feat[:, g_off + 6] = temp_c.astype(np.float32)
    feat[:, g_off + 7] = precip_mm.astype(np.float32)
    feat[:, g_off + 8] = external.weather_missing.astype(np.float32)
    feat[:, g_off + 9] = traffic_idx.astype(np.float32)
    feat[:, g_off + 10] = external.traffic_missing.astype(np.float32)
    feat[:, g_off + 11] = external.event_missing.astype(np.float32)

    targets = calls_imputed.astype(np.float32)
    return feat, targets
