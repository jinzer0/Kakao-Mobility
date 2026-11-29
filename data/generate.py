"""Deterministic synthetic demand & external context generator (V03, V04, V15)."""

from __future__ import annotations

import argparse
import math
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pygeohash as pgh

from common.errors import RunStatus, SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.ids_time import (
    ASIA_SEOUL,
    format_kst_timestamp,
    parse_kst_timestamp,
    validate_run_id,
)
from common.spatial import (
    ZONE_IDS,
    ZONE_INDEX,
    CityConfig,
    SpatialTransformer,
    compute_city_config_hash,
    load_city_config,
)
from common.storage import (
    read_yaml,
    sha256_canonical_json,
    sha256_file,
    write_json,
    write_parquet,
)
from scripts.pipeline_contract import RunManifest, build_stage_error_payload, write_run_manifest

_CALL_COLUMNS: tuple[str, ...] = (
    "call_id",
    "requested_at",
    "origin_x_m",
    "origin_z_m",
    "origin_lat",
    "origin_lon",
    "origin_zone_id",
    "origin_geohash",
    "dest_x_m",
    "dest_z_m",
    "dest_lat",
    "dest_lon",
    "dest_zone_id",
    "dest_geohash",
    "max_wait_s",
    "is_synthetic",
    "is_test_fixture",
    "seed",
)


@dataclass(frozen=True)
class SyntheticDatasetBundle:
    """In-memory bundle of generated synthetic tables and deterministic metadata."""

    calls_df: pd.DataFrame
    weather_df: pd.DataFrame
    events_df: pd.DataFrame
    traffic_df: pd.DataFrame
    bin_observations_df: pd.DataFrame
    metadata: dict[str, Any]


def load_synthetic_config(path: Path | str = "configs/synthetic_data.yaml") -> dict[str, Any]:
    """Load synthetic data YAML configuration."""
    raw = read_yaml(path)
    if not isinstance(raw, dict):
        raise SchemaValidationError(f"Expected mapping in {path}, got {type(raw).__name__}")
    return raw


def _git_sha_or_unknown() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _peak_rss_mb() -> float:
    maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return maxrss / (1024.0 * 1024.0)
    return maxrss / 1024.0


def _build_bin_timestamps(start_dt: datetime, num_bins: int, step_s: int) -> list[datetime]:
    return [start_dt + timedelta(seconds=i * step_s) for i in range(num_bins)]


def _diurnal_multiplier(hours: np.ndarray, is_weekend: np.ndarray) -> np.ndarray:
    """Realistic Seoul taxi diurnal curve: morning rush, afternoon plateau, late-night peak."""
    morning = 0.72 * np.exp(-0.5 * ((hours - 8.5) / 1.4) ** 2)
    lunch = 0.28 * np.exp(-0.5 * ((hours - 13.0) / 2.0) ** 2)
    evening = 0.95 * np.exp(-0.5 * ((hours - 18.8) / 1.7) ** 2)
    nightlife = 0.65 * np.exp(-0.5 * ((hours - 23.2) / 1.6) ** 2)
    dawn_dip = 0.16 + 0.10 * np.sin(2.0 * math.pi * (hours - 6.0) / 24.0)
    weekday_curve = np.clip(dawn_dip + morning + lunch + evening + nightlife, 0.14, None)

    weekend_morning = 0.25 * np.exp(-0.5 * ((hours - 11.0) / 2.2) ** 2)
    weekend_evening = 0.90 * np.exp(-0.5 * ((hours - 19.5) / 2.5) ** 2)
    weekend_night = 0.95 * np.exp(-0.5 * ((hours - 23.5) / 1.9) ** 2)
    weekend_curve = np.clip(0.20 + weekend_morning + weekend_evening + weekend_night, 0.16, None)
    return np.where(is_weekend > 0.5, weekend_curve, weekday_curve)


def _generate_weather(
    bin_starts: list[datetime],
    step_s: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate observed weather (available at bin_end) and noisy forecasts."""
    w_cfg = cfg["weather"]
    n_bins = len(bin_starts)
    epochs = np.array([int(dt.timestamp()) for dt in bin_starts], dtype=np.int64)
    hours = np.array([dt.hour + dt.minute / 60.0 for dt in bin_starts], dtype=np.float64)
    days_elapsed = np.arange(n_bins, dtype=np.float64) * (step_s / 86400.0)

    # Smooth seasonal warming + diurnal temperature + AR noise
    base_temp = float(w_cfg["base_temp_c"]) + float(w_cfg["seasonal_temp_gain_c"]) * (
        days_elapsed / max(days_elapsed[-1], 1.0)
    )
    diurnal = float(w_cfg["diurnal_temp_amp_c"]) * np.sin(2.0 * math.pi * (hours - 8.0) / 24.0)
    temp_noise = np.zeros(n_bins, dtype=np.float64)
    for t in range(1, n_bins):
        temp_noise[t] = 0.94 * temp_noise[t - 1] + rng.normal(0.0, 0.35)
    true_temp = np.round(base_temp + diurnal + temp_noise, 2)

    # Rain episodes lasting 1-4 hours
    true_precip = np.zeros(n_bins, dtype=np.float64)
    prob_per_bin = float(w_cfg["rain_episode_prob_per_day"]) / 288.0
    t = 0
    while t < n_bins:
        if rng.random() < prob_per_bin:
            dur = int(rng.integers(12, 48))
            peak_mm = float(rng.uniform(0.8, 7.5))
            end_t = min(n_bins, t + dur)
            profile = np.sin(np.linspace(0.15, math.pi - 0.15, end_t - t))
            true_precip[t:end_t] = np.maximum(true_precip[t:end_t], np.round(peak_mm * profile, 2))
            t = end_t + 6
        else:
            t += 1

    obs_missing = rng.random(n_bins) < float(w_cfg["missing_rate"])
    obs_temp = np.where(obs_missing, np.nan, true_temp)
    obs_precip = np.where(obs_missing, np.nan, true_precip)

    valid_iso = [format_kst_timestamp(dt) for dt in bin_starts]
    avail_iso = [format_kst_timestamp(dt + timedelta(seconds=step_s)) for dt in bin_starts]

    obs_df = pd.DataFrame(
        {
            "record_type": ["observed"] * n_bins,
            "issued_at": avail_iso,
            "valid_at": valid_iso,
            "available_at": avail_iso,
            "temp_c": obs_temp,
            "precip_mm": obs_precip,
            "is_missing": obs_missing.astype(bool),
            "is_synthetic": [True] * n_bins,
            "seed": [seed] * n_bins,
        }
    )

    # Generate forecasts issued at every 30-min anchor (or every 5-min step up to 30m)
    # Kept compact: forecast issued every 6 bins (30m) for horizons +5m..+30m, plus 1h.
    fc_rows: list[dict[str, Any]] = []
    temp_std = float(w_cfg["forecast_temp_noise_std"])
    precip_rel = float(w_cfg["forecast_precip_rel_noise"])
    for idx in range(0, n_bins - 6, 6):
        issued_dt = bin_starts[idx] + timedelta(seconds=step_s)
        issued_str = format_kst_timestamp(issued_dt)
        for h in range(1, 7):
            target_idx = idx + h
            if target_idx >= n_bins:
                break
            lead_scale = math.sqrt(h / 6.0)
            f_temp = float(
                np.round(true_temp[target_idx] + rng.normal(0.0, temp_std * lead_scale), 2)
            )
            f_precip = float(
                np.round(
                    max(
                        0.0,
                        true_precip[target_idx] * (1.0 + rng.normal(0.0, precip_rel * lead_scale))
                        + (rng.normal(0.0, 0.15) if true_precip[target_idx] > 0 else 0.0),
                    ),
                    2,
                )
            )
            fc_rows.append(
                {
                    "record_type": "forecast",
                    "issued_at": issued_str,
                    "valid_at": valid_iso[target_idx],
                    "available_at": issued_str,
                    "temp_c": f_temp,
                    "precip_mm": f_precip,
                    "is_missing": False,
                    "is_synthetic": True,
                    "seed": seed,
                }
            )

    if fc_rows:
        fc_df = pd.DataFrame(fc_rows)
        weather_df = pd.concat([obs_df, fc_df], ignore_index=True)
    else:
        weather_df = obs_df
    _ = epochs  # referenced for type hygiene if needed
    return weather_df, true_temp, true_precip


def _generate_events(
    bin_starts: list[datetime],
    step_s: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate announced and unannounced events with strict available_at semantics."""
    e_cfg = cfg["events"]
    n_bins = len(bin_starts)
    total_weeks = max((n_bins * step_s) / (7.0 * 86400.0), 1.0 / 7.0)

    n_announced = max(
        1 if n_bins >= 48 else 0, int(round(float(e_cfg["announced_per_week"]) * total_weeks))
    )
    n_unannounced = max(
        1 if n_bins >= 144 else 0,
        int(round(float(e_cfg["unannounced_per_week"]) * total_weeks)),
    )

    event_grid = np.zeros((n_bins, len(ZONE_IDS)), dtype=np.float64)
    rows: list[dict[str, Any]] = []

    specs: list[tuple[str, int]] = [
        ("announced", n_announced),
        ("unannounced", n_unannounced),
    ]
    counter = 0
    lead_hours = int(e_cfg["announced_lead_hours"])
    min_dur = int(e_cfg["min_duration_bins"])
    max_dur = int(e_cfg["max_duration_bins"])
    min_int = float(e_cfg["min_intensity"])
    max_int = float(e_cfg["max_intensity"])
    miss_rate = float(e_cfg["missing_rate"])

    for ann_type, count in specs:
        for _ in range(count):
            if n_bins <= min_dur + 2:
                start_idx = max(0, n_bins // 4)
                dur = max(1, min(min_dur, n_bins - start_idx))
            else:
                start_idx = int(rng.integers(0, n_bins - min_dur))
                dur = int(rng.integers(min_dur, min(max_dur, n_bins - start_idx) + 1))
            end_idx = min(n_bins, start_idx + dur)
            # Bias events slightly toward central & commercial zones
            zone_probs = np.array([0.07, 0.13, 0.08, 0.12, 0.25, 0.15, 0.06, 0.09, 0.05])
            z_idx = int(rng.choice(len(ZONE_IDS), p=zone_probs))
            intensity = float(np.round(rng.uniform(min_int, max_int), 3))
            event_start_dt = bin_starts[start_idx]
            event_end_dt = bin_starts[end_idx - 1] + timedelta(seconds=step_s)
            if ann_type == "announced":
                avail_dt = event_start_dt - timedelta(hours=lead_hours)
            else:
                avail_dt = event_start_dt

            is_missing = bool(rng.random() < miss_rate)
            event_grid[start_idx:end_idx, z_idx] += intensity
            counter += 1
            rows.append(
                {
                    "event_id": f"evt_{seed}_{counter:05d}",
                    "zone_id": ZONE_IDS[z_idx],
                    "event_start": format_kst_timestamp(event_start_dt),
                    "event_end": format_kst_timestamp(event_end_dt),
                    "available_at": format_kst_timestamp(avail_dt),
                    "announcement_type": ann_type,
                    "intensity": intensity,
                    "is_missing": is_missing,
                    "is_synthetic": True,
                    "seed": seed,
                }
            )

    if rows:
        events_df = (
            pd.DataFrame(rows).sort_values(["event_start", "event_id"]).reset_index(drop=True)
        )
    else:
        events_df = pd.DataFrame(
            columns=[
                "event_id",
                "zone_id",
                "event_start",
                "event_end",
                "available_at",
                "announcement_type",
                "intensity",
                "is_missing",
                "is_synthetic",
                "seed",
            ]
        )
    return events_df, event_grid


def _sample_coordinates_in_zones(
    zone_indices: np.ndarray,
    city: CityConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (x_m, z_m) strictly inside each zone's [min, max) box."""
    block = city.grid.block_size_m
    ox = city.grid.origin_x_m
    oz = city.grid.origin_z_m
    rows = zone_indices // 3
    cols = zone_indices % 3
    eps = 1e-3
    x_m = (
        ox + (cols.astype(np.float64) + rng.uniform(eps, 1.0 - eps, size=len(zone_indices))) * block
    )
    z_m = (
        oz + (rows.astype(np.float64) + rng.uniform(eps, 1.0 - eps, size=len(zone_indices))) * block
    )
    return x_m, z_m


def generate_dataset(
    cfg: dict[str, Any],
    *,
    city: CityConfig | None = None,
    seed: int | None = None,
    mode: str = "full",
    hours: int | None = None,
    weeks: int | None = None,
) -> SyntheticDatasetBundle:
    """Deterministically generate synthetic calls, weather, events, traffic, and bin obs."""
    city_cfg = city or load_city_config(cfg.get("city_config_path", "configs/city.yaml"))
    tf = SpatialTransformer(city_cfg)
    used_seed = int(cfg["master_seed"] if seed is None else seed)
    rng = np.random.default_rng(used_seed)

    step_s = int(cfg.get("step_s", 300))
    start_dt = parse_kst_timestamp(cfg["start_time"])
    if weeks is not None:
        total_seconds = weeks * 7 * 86400
    elif hours is not None:
        total_seconds = hours * 3600
    elif mode == "full":
        total_seconds = int(cfg["periods"]["full_weeks"]) * 7 * 86400
    elif mode == "smoke":
        total_seconds = int(cfg["periods"]["smoke_hours"]) * 3600
    elif mode == "sample":
        total_seconds = int(cfg["periods"]["sample_hours"]) * 3600
    else:
        raise SchemaValidationError(f"Unsupported generation mode: {mode!r}")

    if total_seconds % step_s != 0 or total_seconds <= 0:
        raise SchemaValidationError(
            f"Duration {total_seconds}s must be a positive multiple of step_s={step_s}"
        )
    num_bins = total_seconds // step_s
    bin_starts = _build_bin_timestamps(start_dt, num_bins, step_s)

    weather_df, true_temp, true_precip = _generate_weather(bin_starts, step_s, cfg, rng, used_seed)
    events_df, event_grid = _generate_events(bin_starts, step_s, cfg, rng, used_seed)

    holiday_set = set(str(d) for d in cfg.get("holidays", []))
    hours_arr = np.array([dt.hour + dt.minute / 60.0 for dt in bin_starts], dtype=np.float64)
    dow_arr = np.array([dt.weekday() for dt in bin_starts], dtype=np.int64)
    is_weekend = (dow_arr >= 5).astype(np.float64)
    is_holiday = np.array(
        [1.0 if dt.date().isoformat() in holiday_set else 0.0 for dt in bin_starts]
    )

    diurnal = _diurnal_multiplier(hours_arr, is_weekend)
    d_cfg = cfg["demand_process"]
    weekend_night = np.where(
        ((dow_arr == 4) | (dow_arr == 5)) & ((hours_arr >= 21.0) | (hours_arr < 3.0)),
        float(d_cfg["weekend_night_boost"]),
        1.0,
    )
    holiday_mult = np.where(is_holiday > 0.5, float(d_cfg["holiday_multiplier"]), 1.0)
    rain_mult = 1.0 + np.minimum(
        float(d_cfg["rain_boost_cap"]),
        float(d_cfg["rain_boost_per_mm"]) * true_precip,
    )

    base_rates = np.array(
        [float(cfg["zone_base_rates"][zid]) for zid in ZONE_IDS], dtype=np.float64
    )

    # Neighbor adjacency matrix (row-normalized 4-connected Manhattan neighbors)
    adj = np.zeros((len(ZONE_IDS), len(ZONE_IDS)), dtype=np.float64)
    for zid in ZONE_IDS:
        i = ZONE_INDEX[zid]
        nbrs = tf.zone_neighbors(zid)
        for nz in nbrs:
            adj[i, ZONE_INDEX[nz]] = 1.0 / len(nbrs)

    rho = float(d_cfg["ar_rho"])
    sigma = float(d_cfg["ar_sigma"])
    spillover_w = float(d_cfg["neighbor_spillover_weight"])

    latent_ar = np.zeros(len(ZONE_IDS), dtype=np.float64)
    prev_norm_counts = np.ones(len(ZONE_IDS), dtype=np.float64)
    true_counts = np.zeros((num_bins, len(ZONE_IDS)), dtype=np.int64)
    true_lambdas = np.zeros((num_bins, len(ZONE_IDS)), dtype=np.float64)

    for t in range(num_bins):
        latent_ar = rho * latent_ar + rng.normal(0.0, sigma, size=len(ZONE_IDS))
        neighbor_effect = 1.0 + spillover_w * (adj @ (prev_norm_counts - 1.0))
        neighbor_effect = np.clip(neighbor_effect, 0.75, 1.50)
        event_mult = 1.0 + 0.85 * event_grid[t]
        lam = (
            base_rates
            * diurnal[t]
            * weekend_night[t]
            * holiday_mult[t]
            * rain_mult[t]
            * neighbor_effect
            * event_mult
            * np.exp(np.clip(latent_ar, -0.8, 0.8))
        )
        lam = np.clip(lam, 0.01, 60.0)
        counts = rng.poisson(lam)
        true_lambdas[t] = lam
        true_counts[t] = counts
        prev_norm_counts = np.clip(counts / np.maximum(base_rates, 0.2), 0.2, 3.0)

    # Simulated collection outage (distinct from 0-call bins!)
    calls_missing_mask = rng.random((num_bins, len(ZONE_IDS))) < float(d_cfg["calls_missing_rate"])
    # Ensure smoke/sample datasets never wipe out all calls
    if num_bins <= 288:
        calls_missing_mask[0, :] = False
    observed_counts = np.where(calls_missing_mask, 0, true_counts)

    # Traffic congestion index correlated with total city demand and rain
    t_cfg = cfg["traffic"]
    total_demand_norm = observed_counts.sum(axis=1) / max(float(base_rates.sum()), 1.0)
    raw_traffic = (
        float(t_cfg["base_congestion"])
        + float(t_cfg["demand_weight"]) * np.tanh(total_demand_norm / 2.2)
        + float(t_cfg["rain_weight"]) * np.tanh(true_precip / 4.0)
        + rng.normal(0.0, 0.04, size=num_bins)
    )
    raw_traffic = np.clip(np.round(raw_traffic, 4), 0.02, 0.99)
    traffic_missing = rng.random(num_bins) < float(t_cfg["missing_rate"])
    traffic_vals = np.where(traffic_missing, np.nan, raw_traffic)
    bin_start_iso = [format_kst_timestamp(dt) for dt in bin_starts]
    bin_end_iso = [format_kst_timestamp(dt + timedelta(seconds=step_s)) for dt in bin_starts]

    traffic_df = pd.DataFrame(
        {
            "timestamp": bin_start_iso,
            "available_at": bin_end_iso,
            "traffic_congestion_idx": traffic_vals,
            "is_missing": traffic_missing.astype(bool),
            "is_synthetic": [True] * num_bins,
            "seed": [used_seed] * num_bins,
        }
    )

    # Expand individual CallRecord events for all non-missing positive bins
    flat_counts = observed_counts.ravel()
    total_calls = int(flat_counts.sum())
    if total_calls > 0:
        bin_idx_grid, zone_idx_grid = np.meshgrid(
            np.arange(num_bins, dtype=np.int64),
            np.arange(len(ZONE_IDS), dtype=np.int64),
            indexing="ij",
        )
        call_bin_idx = np.repeat(bin_idx_grid.ravel(), flat_counts)
        call_origin_z_idx = np.repeat(zone_idx_grid.ravel(), flat_counts)

        # Within-bin second offsets sorted with bin index -> deterministic chronological order
        sec_offsets = rng.integers(0, step_s, size=total_calls, dtype=np.int64)
        base_epochs = np.array([int(dt.timestamp()) for dt in bin_starts], dtype=np.int64)
        call_epochs = base_epochs[call_bin_idx] + sec_offsets

        # Sort by (epoch, origin_zone, rng tiebreaker)
        order = np.lexsort((call_origin_z_idx, call_epochs))
        call_epochs = call_epochs[order]
        call_origin_z_idx = call_origin_z_idx[order]

        # Sample destination zones (slight gravity bias toward hub zones)
        dest_weights = base_rates / base_rates.sum()
        call_dest_z_idx = rng.choice(len(ZONE_IDS), size=total_calls, p=dest_weights)

        ox_m, oz_m = _sample_coordinates_in_zones(call_origin_z_idx, city_cfg, rng)
        dx_m, dz_m = _sample_coordinates_in_zones(call_dest_z_idx, city_cfg, rng)

        tf_cfg = city_cfg.coordinate_transform
        grid_cfg = city_cfg.grid
        o_lat = tf_cfg.origin_lat + (oz_m - grid_cfg.origin_z_m) / tf_cfg.meters_per_deg_lat
        o_lon = tf_cfg.origin_lon + (ox_m - grid_cfg.origin_x_m) / tf_cfg.meters_per_deg_lon
        d_lat = tf_cfg.origin_lat + (dz_m - grid_cfg.origin_z_m) / tf_cfg.meters_per_deg_lat
        d_lon = tf_cfg.origin_lon + (dx_m - grid_cfg.origin_x_m) / tf_cfg.meters_per_deg_lon

        prec = tf_cfg.geohash_precision
        o_gh = [
            str(pgh.encode(float(la), float(lo), precision=prec))
            for la, lo in zip(o_lat, o_lon, strict=True)
        ]
        d_gh = [
            str(pgh.encode(float(la), float(lo), precision=prec))
            for la, lo in zip(d_lat, d_lon, strict=True)
        ]
        req_iso = [datetime.fromtimestamp(int(ep), tz=ASIA_SEOUL).isoformat() for ep in call_epochs]
        call_ids = [f"call_{used_seed}_{i + 1:07d}" for i in range(total_calls)]
        max_wait = int(d_cfg["max_wait_s"])

        calls_df = pd.DataFrame(
            {
                "call_id": call_ids,
                "requested_at": req_iso,
                "origin_x_m": ox_m,
                "origin_z_m": oz_m,
                "origin_lat": o_lat,
                "origin_lon": o_lon,
                "origin_zone_id": [ZONE_IDS[z] for z in call_origin_z_idx],
                "origin_geohash": o_gh,
                "dest_x_m": dx_m,
                "dest_z_m": dz_m,
                "dest_lat": d_lat,
                "dest_lon": d_lon,
                "dest_zone_id": [ZONE_IDS[z] for z in call_dest_z_idx],
                "dest_geohash": d_gh,
                "max_wait_s": np.full(total_calls, max_wait, dtype=np.int64),
                "is_synthetic": np.ones(total_calls, dtype=bool),
                "is_test_fixture": np.zeros(total_calls, dtype=bool),
                "seed": np.full(total_calls, used_seed, dtype=np.int64),
            }
        )
    else:
        calls_df = pd.DataFrame(columns=list(_CALL_COLUMNS))

    # Bin-level telemetry table distinguishing 0-call bins vs missing collection bins
    obs_rows_bins = np.repeat(np.arange(num_bins, dtype=np.int64), len(ZONE_IDS))
    obs_rows_zones = np.tile(np.arange(len(ZONE_IDS), dtype=np.int64), num_bins)
    bin_observations_df = pd.DataFrame(
        {
            "bin_start": [bin_start_iso[i] for i in obs_rows_bins],
            "bin_end": [bin_end_iso[i] for i in obs_rows_bins],
            "zone_id": [ZONE_IDS[z] for z in obs_rows_zones],
            "observed_calls": observed_counts.ravel().astype(np.int64),
            "calls_missing": calls_missing_mask.ravel().astype(bool),
            "true_lambda": np.round(true_lambdas.ravel(), 4),
        }
    )

    zero_bins = int(np.sum((observed_counts == 0) & (~calls_missing_mask)))
    missing_bins = int(np.sum(calls_missing_mask))
    metadata: dict[str, Any] = {
        "schema_version": str(cfg.get("schema_version", "1.0.0")),
        "mode": mode,
        "seed": used_seed,
        "city_config_hash": compute_city_config_hash(city_cfg),
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "start_time": format_kst_timestamp(start_dt),
        "end_time": bin_end_iso[-1],
        "step_s": step_s,
        "num_bins": num_bins,
        "num_zones": len(ZONE_IDS),
        "num_zone_time_rows": num_bins * len(ZONE_IDS),
        "total_calls": total_calls,
        "zero_call_zone_bins": zero_bins,
        "missing_call_zone_bins": missing_bins,
        "num_weather_rows": int(len(weather_df)),
        "num_events": int(len(events_df)),
        "num_traffic_rows": int(len(traffic_df)),
    }
    return SyntheticDatasetBundle(
        calls_df=calls_df,
        weather_df=weather_df,
        events_df=events_df,
        traffic_df=traffic_df,
        bin_observations_df=bin_observations_df,
        metadata=metadata,
    )


def compute_dataset_hashes(bundle: SyntheticDatasetBundle) -> dict[str, str]:
    """Compute deterministic SHA-256 hashes of sorted dataset tables."""

    # Use pyarrow / pandas canonical hashing over deterministic JSON/CSV-free byte buffers
    def _df_hash(df: pd.DataFrame) -> str:
        # Handle float NaN stably by formatting JSON-safe records or pandas util hash
        hashed = pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()
        import hashlib

        return hashlib.sha256(hashed + "|".join(df.columns).encode("utf-8")).hexdigest()

    return {
        "calls_sha256": _df_hash(bundle.calls_df),
        "weather_sha256": _df_hash(bundle.weather_df),
        "events_sha256": _df_hash(bundle.events_df),
        "traffic_sha256": _df_hash(bundle.traffic_df),
        "bin_observations_sha256": _df_hash(bundle.bin_observations_df),
    }


def save_dataset_bundle(
    bundle: SyntheticDatasetBundle,
    output_dir: Path | str,
    *,
    run_id: str | None = None,
) -> dict[str, Path]:
    """Persist generated Parquet tables, metadata, and fail-closed run manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "calls": write_parquet(out / "calls.parquet", bundle.calls_df),
        "weather": write_parquet(out / "weather.parquet", bundle.weather_df),
        "events": write_parquet(out / "events.parquet", bundle.events_df),
        "traffic": write_parquet(out / "traffic.parquet", bundle.traffic_df),
        "bin_observations": write_parquet(
            out / "bin_observations.parquet", bundle.bin_observations_df
        ),
    }
    table_hashes = compute_dataset_hashes(bundle)
    file_hashes = {k: sha256_file(p) for k, p in paths.items()}
    meta = dict(bundle.metadata)
    meta["table_hashes"] = table_hashes
    meta["file_hashes"] = file_hashes
    paths["metadata"] = write_json(out / "metadata.json", meta)

    if run_id is not None:
        validate_run_id(run_id)
        manifest = RunManifest(
            run_id=run_id,
            stage=f"data_generate_{bundle.metadata['mode']}",
            status=RunStatus.SUCCEEDED,
            city_config_hash=str(bundle.metadata["city_config_hash"]),
            feature_schema_hash=str(bundle.metadata["feature_schema_hash"]),
            git_sha=_git_sha_or_unknown(),
            master_seed=int(bundle.metadata["seed"]),
            data_version=f"synth_{bundle.metadata['mode']}_seed{bundle.metadata['seed']}",
            artifacts={k: str(v) for k, v in paths.items()},
            artifact_hashes={**file_hashes, "metadata": sha256_file(paths["metadata"])},
        )
        paths["run_manifest"] = write_run_manifest(out, manifest)
    return paths


def run_stress_benchmark(
    cfg: dict[str, Any],
    output_dir: Path | str,
    *,
    num_calls: int | None = None,
    seed: int | None = None,
    run_id: str = "stress_1m_calls",
) -> dict[str, Any]:
    """Benchmark >=1M call generation, Geohash+grid spatial mapping, and 5-min aggregation (V15)."""
    validate_run_id(run_id)
    city_cfg = load_city_config(cfg.get("city_config_path", "configs/city.yaml"))
    tf = SpatialTransformer(city_cfg)
    _ = tf.geohash_zone_index  # warm up Geohash candidate index

    total_calls = int(
        cfg.get("stress_benchmark", {}).get("num_calls", 1_000_000)
        if num_calls is None
        else num_calls
    )
    batch_size = int(cfg.get("stress_benchmark", {}).get("batch_size", 200_000))
    used_seed = int(cfg["master_seed"] if seed is None else seed)
    rng = np.random.default_rng(used_seed)

    start_dt = parse_kst_timestamp(cfg["start_time"])
    base_epoch = int(start_dt.timestamp())
    horizon_s = 18 * 7 * 86400
    step_s = int(cfg.get("step_s", 300))

    grid_cfg = city_cfg.grid
    tf_cfg = city_cfg.coordinate_transform
    prec = tf_cfg.geohash_precision
    zone_counts = np.zeros((horizon_s // step_s, len(ZONE_IDS)), dtype=np.int64)

    t0 = time.perf_counter()
    processed = 0
    while processed < total_calls:
        n = min(batch_size, total_calls - processed)
        x_m = rng.uniform(grid_cfg.origin_x_m + 1e-3, grid_cfg.max_x_m - 1e-3, size=n)
        z_m = rng.uniform(grid_cfg.origin_z_m + 1e-3, grid_cfg.max_z_m - 1e-3, size=n)
        lat = tf_cfg.origin_lat + (z_m - grid_cfg.origin_z_m) / tf_cfg.meters_per_deg_lat
        lon = tf_cfg.origin_lon + (x_m - grid_cfg.origin_x_m) / tf_cfg.meters_per_deg_lon
        # Spatial Geohash encoding + rectangular grid zone assignment
        _ = [
            pgh.encode(float(la), float(lo), precision=prec)
            for la, lo in zip(lat, lon, strict=True)
        ]
        cols = np.clip(
            np.floor((x_m - grid_cfg.origin_x_m) / grid_cfg.block_size_m).astype(np.int64),
            0,
            2,
        )
        rows = np.clip(
            np.floor((z_m - grid_cfg.origin_z_m) / grid_cfg.block_size_m).astype(np.int64),
            0,
            2,
        )
        z_idx = rows * 3 + cols
        rel_s = rng.integers(0, horizon_s, size=n, dtype=np.int64)
        b_idx = rel_s // step_s
        np.add.at(zone_counts, (b_idx, z_idx), 1)
        _ = base_epoch + rel_s
        processed += n

    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    peak_rss_mb = _peak_rss_mb()
    throughput = float(total_calls / elapsed_s)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "run_id": run_id,
        "seed": used_seed,
        "num_calls_processed": total_calls,
        "aggregated_calls_checksum": int(zone_counts.sum()),
        "num_bins": int(zone_counts.shape[0]),
        "num_zones": int(zone_counts.shape[1]),
        "elapsed_s": round(elapsed_s, 4),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "throughput_calls_per_s": round(throughput, 2),
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "city_config_hash": compute_city_config_hash(city_cfg),
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
    }
    report_path = write_json(out / "stress_benchmark.json", report)
    manifest = RunManifest(
        run_id=run_id,
        stage="data_stress_benchmark",
        status=RunStatus.SUCCEEDED,
        city_config_hash=report["city_config_hash"],
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha=_git_sha_or_unknown(),
        master_seed=used_seed,
        data_version=f"stress_{total_calls}_seed{used_seed}",
        artifacts={"stress_benchmark": str(report_path)},
        artifact_hashes={"stress_benchmark": sha256_file(report_path)},
    )
    write_run_manifest(out, manifest)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic Kakao Mobility data."
    )
    parser.add_argument("--config", default="configs/synthetic_data.yaml")
    parser.add_argument("--mode", choices=["smoke", "sample", "full", "stress"], default="smoke")
    parser.add_argument("--output-dir", default="outputs/w1/data_smoke")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--hours", type=int, default=None)
    parser.add_argument("--weeks", type=int, default=None)
    parser.add_argument("--num-calls", type=int, default=None)
    args = parser.parse_args(argv)

    run_id = args.run_id or f"w1_data_{args.mode}"
    out = Path(args.output_dir)
    cfg = load_synthetic_config(args.config)
    city_cfg = load_city_config(cfg.get("city_config_path", "configs/city.yaml"))

    try:
        if args.mode == "stress":
            report = run_stress_benchmark(
                cfg,
                out,
                num_calls=args.num_calls,
                seed=args.seed,
                run_id=run_id,
            )
            print(sha256_canonical_json(report))
            return 0

        bundle = generate_dataset(
            cfg,
            city=city_cfg,
            seed=args.seed,
            mode=args.mode,
            hours=args.hours,
            weeks=args.weeks,
        )
        paths = save_dataset_bundle(bundle, out, run_id=run_id)
        summary = {
            "run_id": run_id,
            "mode": args.mode,
            "total_calls": bundle.metadata["total_calls"],
            "num_bins": bundle.metadata["num_bins"],
            "num_zone_time_rows": bundle.metadata["num_zone_time_rows"],
            "metadata_path": str(paths["metadata"]),
        }
        print(summary)
        return 0
    except Exception as exc:
        fail_manifest = RunManifest(
            run_id=run_id,
            stage=f"data_generate_{args.mode}",
            status=RunStatus.FAILED,
            city_config_hash=compute_city_config_hash(city_cfg),
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            git_sha=_git_sha_or_unknown(),
            master_seed=int(cfg["master_seed"] if args.seed is None else args.seed),
            error_message=str(exc),
        )
        write_run_manifest(out, fail_manifest)
        print(build_stage_error_payload(f"data_generate_{args.mode}", exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
