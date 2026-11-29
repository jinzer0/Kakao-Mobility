"""Causal external data joins (available_at <= cutoff) and backward-only imputation (V05)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from common.ids_time import parse_kst_timestamp
from common.protocols import assert_no_future_leakage
from common.spatial import ZONE_IDS, ZONE_INDEX


@dataclass(frozen=True)
class AlignedExternalArrays:
    """External signals aligned to [num_bins] (global) and [num_bins, 9] (per-zone)."""

    temp_c: np.ndarray  # [T]
    precip_mm: np.ndarray  # [T]
    weather_missing: np.ndarray  # [T]
    traffic_congestion_idx: np.ndarray  # [T]
    traffic_missing: np.ndarray  # [T]
    event_intensity: np.ndarray  # [T, 9]
    event_missing: np.ndarray  # [T]


def filter_records_as_of(
    df: pd.DataFrame,
    as_of: datetime | str,
    *,
    available_col: str = "available_at",
    strict_raise: bool = False,
    label: str = "external",
) -> pd.DataFrame:
    """Enforce available_at <= as_of (either raising FutureLeakageError or filtering)."""
    if len(df) == 0 or available_col not in df.columns:
        return df.copy()
    cutoff = parse_kst_timestamp(as_of)
    if strict_raise:
        assert_no_future_leakage(cutoff, df[available_col].tolist(), label=label)
        return df.copy()
    avail_ts = pd.to_datetime(df[available_col], utc=True)
    cutoff_utc = pd.Timestamp(cutoff).tz_convert("UTC")
    return df.loc[avail_ts <= cutoff_utc].copy()


def _ffill_1d(arr: np.ndarray) -> np.ndarray:
    """Strictly forward-fill (carry past values forward only; never look into future)."""
    out = arr.astype(np.float64, copy=True)
    last_val = np.nan
    for i in range(len(out)):
        if np.isfinite(out[i]):
            last_val = out[i]
        elif np.isfinite(last_val):
            out[i] = last_val
    return out


def _ffill_2d_cols(arr: np.ndarray) -> np.ndarray:
    """Forward-fill each column independently (backward-in-time only)."""
    out = arr.astype(np.float64, copy=True)
    for col in range(out.shape[1]):
        out[:, col] = _ffill_1d(out[:, col])
    return out


def join_external_as_of(
    axis_df: pd.DataFrame,
    *,
    weather_df: pd.DataFrame | None = None,
    events_df: pd.DataFrame | None = None,
    traffic_df: pd.DataFrame | None = None,
    as_of: datetime | str | None = None,
    strict_raise_on_future: bool = False,
) -> AlignedExternalArrays:
    """Join weather, traffic, and events onto the temporal grid using available_at <= cutoff.

    Missingness flags are preserved BEFORE backward-only imputation.
    For leading NaNs (before any valid observation), values remain NaN so the caller
    can fill them with train-only medians (after splitting, preventing Val/Test leakage).
    """
    num_bins = len(axis_df)
    start_epochs = np.array([int(dt.timestamp()) for dt in axis_df["bin_start_dt"]], dtype=np.int64)
    end_epochs = np.array([int(dt.timestamp()) for dt in axis_df["bin_end_dt"]], dtype=np.int64)
    step_s = int(end_epochs[0] - start_epochs[0]) if num_bins > 0 else 300
    t0_epoch = int(start_epochs[0]) if num_bins > 0 else 0
    t_end_epoch = int(end_epochs[-1]) if num_bins > 0 else 0

    cutoff_epoch = int(parse_kst_timestamp(as_of).timestamp()) if as_of is not None else None

    temp_c = np.full(num_bins, np.nan, dtype=np.float64)
    precip_mm = np.full(num_bins, np.nan, dtype=np.float64)
    weather_missing = np.ones(num_bins, dtype=np.float64)

    if weather_df is not None and len(weather_df) > 0:
        w = weather_df
        if "record_type" in w.columns:
            obs = w.loc[w["record_type"] == "observed"].copy()
            if len(obs) == 0:
                obs = w.copy()
        else:
            obs = w.copy()
        if as_of is not None:
            obs = filter_records_as_of(
                obs, as_of, strict_raise=strict_raise_on_future, label="weather"
            )
        if len(obs) > 0:
            valid_ts = pd.to_datetime(obs["valid_at"], utc=True)
            avail_ts = pd.to_datetime(obs["available_at"], utc=True)
            valid_ep = (valid_ts.astype("int64") // 1_000_000_000).to_numpy()
            avail_ep = (avail_ts.astype("int64") // 1_000_000_000).to_numpy()
            in_range = (valid_ep >= t0_epoch) & (valid_ep < t_end_epoch)
            if cutoff_epoch is not None:
                in_range &= avail_ep <= cutoff_epoch
            if np.any(in_range):
                b_idx = (valid_ep[in_range] - t0_epoch) // step_s
                # Only allow observations available by that bin's end (or cutoff)
                allowed = avail_ep[in_range] <= end_epochs[b_idx]
                b_idx = b_idx[allowed]
                sub = obs.loc[in_range].iloc[allowed]
                is_miss = (
                    sub["is_missing"].to_numpy(dtype=bool)
                    if "is_missing" in sub.columns
                    else np.zeros(len(sub), dtype=bool)
                )
                t_vals = sub["temp_c"].to_numpy(dtype=np.float64)
                p_vals = sub["precip_mm"].to_numpy(dtype=np.float64)
                is_miss = is_miss | (~np.isfinite(t_vals)) | (~np.isfinite(p_vals))

                valid_obs = ~is_miss
                temp_c[b_idx[valid_obs]] = t_vals[valid_obs]
                precip_mm[b_idx[valid_obs]] = p_vals[valid_obs]
                weather_missing[b_idx[valid_obs]] = 0.0
                weather_missing[b_idx[is_miss]] = 1.0

    traffic_idx = np.full(num_bins, np.nan, dtype=np.float64)
    traffic_missing = np.ones(num_bins, dtype=np.float64)
    if traffic_df is not None and len(traffic_df) > 0:
        tr = traffic_df
        if as_of is not None:
            tr = filter_records_as_of(
                tr, as_of, strict_raise=strict_raise_on_future, label="traffic"
            )
        if len(tr) > 0:
            ts_ep = (
                pd.to_datetime(tr["timestamp"], utc=True).astype("int64") // 1_000_000_000
            ).to_numpy()
            av_ep = (
                pd.to_datetime(tr["available_at"], utc=True).astype("int64") // 1_000_000_000
            ).to_numpy()
            in_range = (ts_ep >= t0_epoch) & (ts_ep < t_end_epoch)
            if cutoff_epoch is not None:
                in_range &= av_ep <= cutoff_epoch
            if np.any(in_range):
                b_idx = (ts_ep[in_range] - t0_epoch) // step_s
                allowed = av_ep[in_range] <= end_epochs[b_idx]
                b_idx = b_idx[allowed]
                sub = tr.loc[in_range].iloc[allowed]
                vals = sub["traffic_congestion_idx"].to_numpy(dtype=np.float64)
                is_miss = (
                    sub["is_missing"].to_numpy(dtype=bool)
                    if "is_missing" in sub.columns
                    else np.zeros(len(sub), dtype=bool)
                )
                is_miss = is_miss | (~np.isfinite(vals))
                ok = ~is_miss
                traffic_idx[b_idx[ok]] = vals[ok]
                traffic_missing[b_idx[ok]] = 0.0
                traffic_missing[b_idx[is_miss]] = 1.0

    event_intensity = np.zeros((num_bins, len(ZONE_IDS)), dtype=np.float64)
    event_missing = np.zeros(num_bins, dtype=np.float64)
    if events_df is not None and len(events_df) > 0:
        ev = events_df
        if as_of is not None:
            ev = filter_records_as_of(
                ev, as_of, strict_raise=strict_raise_on_future, label="events"
            )
        if len(ev) > 0:
            ev_starts = (
                pd.to_datetime(ev["event_start"], utc=True).astype("int64") // 1_000_000_000
            ).to_numpy()
            ev_ends = (
                pd.to_datetime(ev["event_end"], utc=True).astype("int64") // 1_000_000_000
            ).to_numpy()
            ev_avail = (
                pd.to_datetime(ev["available_at"], utc=True).astype("int64") // 1_000_000_000
            ).to_numpy()
            ev_int = ev["intensity"].to_numpy(dtype=np.float64)
            ev_miss = (
                ev["is_missing"].to_numpy(dtype=bool)
                if "is_missing" in ev.columns
                else np.zeros(len(ev), dtype=bool)
            )
            ev_zones = [ZONE_INDEX[str(z)] for z in ev["zone_id"]]

            for i in range(len(ev)):
                s_ep = int(ev_starts[i])
                e_ep = int(ev_ends[i])
                a_ep = int(ev_avail[i])
                z_i = ev_zones[i]
                # Half-open overlap with [start, end) AND causal availability <= bin_end
                b_lo = max(0, (s_ep - t0_epoch) // step_s)
                b_hi = min(num_bins, int(np.ceil((e_ep - t0_epoch) / step_s)))
                if b_hi <= b_lo:
                    continue
                for b in range(b_lo, b_hi):
                    if start_epochs[b] < e_ep and end_epochs[b] > s_ep and a_ep <= end_epochs[b]:
                        if ev_miss[i] or not np.isfinite(ev_int[i]):
                            event_missing[b] = 1.0
                        else:
                            event_intensity[b, z_i] += ev_int[i]

    # Backward-only forward fill (never looking into the future!)
    temp_c = _ffill_1d(temp_c)
    precip_mm = _ffill_1d(precip_mm)
    traffic_idx = _ffill_1d(traffic_idx)

    return AlignedExternalArrays(
        temp_c=temp_c,
        precip_mm=precip_mm,
        weather_missing=weather_missing,
        traffic_congestion_idx=traffic_idx,
        traffic_missing=traffic_missing,
        event_intensity=event_intensity,
        event_missing=event_missing,
    )


def impute_calls_backward_only(calls_counts: np.ndarray) -> np.ndarray:
    """Forward-fill missing call counts along time axis (backward-in-time only)."""
    return _ffill_2d_cols(calls_counts)
