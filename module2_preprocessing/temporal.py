"""Temporal gridding: complete 5-min bins, 0-call vs missingness distinction, causal cutoff."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from common.errors import SchemaValidationError
from common.ids_time import format_kst_timestamp, parse_kst_timestamp
from common.spatial import ZONE_IDS, ZONE_INDEX, SpatialTransformer
from module2_preprocessing.spatial import map_calls_to_zones


def build_complete_time_axis(
    start_time: datetime | str,
    end_time: datetime | str,
    *,
    step_s: int = 300,
) -> pd.DataFrame:
    """Create a complete half-open [bin_start, bin_end) 5-min temporal axis in Asia/Seoul."""
    if step_s <= 0:
        raise SchemaValidationError(f"step_s must be positive, got {step_s}")
    start_dt = parse_kst_timestamp(start_time)
    end_dt = parse_kst_timestamp(end_time)
    total_s = int(round((end_dt - start_dt).total_seconds()))
    if total_s <= 0 or total_s % step_s != 0:
        raise SchemaValidationError(
            f"Time span ({start_dt.isoformat()} -> {end_dt.isoformat()}) "
            f"must be a positive multiple of step_s={step_s}"
        )
    num_bins = total_s // step_s
    starts = [start_dt + timedelta(seconds=i * step_s) for i in range(num_bins)]
    ends = [s + timedelta(seconds=step_s) for s in starts]
    return pd.DataFrame(
        {
            "bin_idx": np.arange(num_bins, dtype=np.int64),
            "bin_start_dt": starts,
            "bin_end_dt": ends,
            "bin_start": [format_kst_timestamp(s) for s in starts],
            "bin_end": [format_kst_timestamp(e) for e in ends],
        }
    )


def aggregate_calls_to_grid(
    calls_df: pd.DataFrame,
    *,
    start_time: datetime | str,
    end_time: datetime | str,
    step_s: int = 300,
    bin_observations_df: pd.DataFrame | None = None,
    tf: SpatialTransformer | None = None,
    as_of: datetime | str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Aggregate calls onto complete [num_bins, 9] grid, separating 0-calls from missingness.

    Returns:
        axis_df: DataFrame with [bin_idx, bin_start_dt, bin_end_dt, bin_start, bin_end]
        calls_counts: float64 array of shape [num_bins, 9] (NaN where calls_missing == 1.0)
        calls_missing: float64 array of shape [num_bins, 9] in {0.0, 1.0}
    """
    axis_df = build_complete_time_axis(start_time, end_time, step_s=step_s)
    num_bins = len(axis_df)
    start_epoch = int(axis_df["bin_start_dt"].iloc[0].timestamp())
    end_epoch = int(axis_df["bin_end_dt"].iloc[-1].timestamp())

    cutoff_epoch: int | None = None
    if as_of is not None:
        cutoff_epoch = int(parse_kst_timestamp(as_of).timestamp())

    counts = np.zeros((num_bins, len(ZONE_IDS)), dtype=np.float64)
    missing = np.zeros((num_bins, len(ZONE_IDS)), dtype=np.float64)

    if len(calls_df) > 0:
        if "mapped_zone_id" in calls_df.columns:
            mapped = calls_df
            zone_col = "mapped_zone_id"
        elif tf is not None:
            mapped = map_calls_to_zones(calls_df, tf)
            zone_col = "mapped_zone_id"
        elif "origin_zone_id" in calls_df.columns:
            mapped = calls_df
            zone_col = "origin_zone_id"
        else:
            raise SchemaValidationError(
                "Need SpatialTransformer tf or origin_zone_id to aggregate calls"
            )

        req_ts = pd.to_datetime(mapped["requested_at"], utc=True)
        req_epochs = (req_ts.astype("int64") // 1_000_000_000).to_numpy()
        valid_mask = (req_epochs >= start_epoch) & (req_epochs < end_epoch)
        if cutoff_epoch is not None:
            valid_mask &= req_epochs < cutoff_epoch

        if np.any(valid_mask):
            b_idx = (req_epochs[valid_mask] - start_epoch) // step_s
            z_series = mapped.loc[valid_mask, zone_col]
            z_idx = np.array([ZONE_INDEX[str(z)] for z in z_series], dtype=np.int64)
            np.add.at(counts, (b_idx, z_idx), 1.0)

    if bin_observations_df is not None and len(bin_observations_df) > 0:
        obs = bin_observations_df
        obs_start_ts = pd.to_datetime(obs["bin_start"], utc=True)
        obs_epochs = (obs_start_ts.astype("int64") // 1_000_000_000).to_numpy()
        obs_end_epochs = obs_epochs + step_s
        obs_mask = (obs_epochs >= start_epoch) & (obs_epochs < end_epoch)
        if cutoff_epoch is not None:
            obs_mask &= obs_end_epochs <= cutoff_epoch
        if np.any(obs_mask):
            sub = obs.loc[obs_mask]
            sub_b = (obs_epochs[obs_mask] - start_epoch) // step_s
            sub_z = np.array([ZONE_INDEX[str(z)] for z in sub["zone_id"]], dtype=np.int64)
            sub_miss = sub["calls_missing"].to_numpy(dtype=bool)
            missing[sub_b[sub_miss], sub_z[sub_miss]] = 1.0
            counts[missing > 0.5] = np.nan

    # Any bin whose bin_end exceeds as_of is not yet closed -> mark missing if evaluated at as_of
    if cutoff_epoch is not None:
        bin_ends = np.array([int(dt.timestamp()) for dt in axis_df["bin_end_dt"]], dtype=np.int64)
        future_bins = bin_ends > cutoff_epoch
        if np.any(future_bins):
            missing[future_bins, :] = 1.0
            counts[future_bins, :] = np.nan

    return axis_df, counts, missing
