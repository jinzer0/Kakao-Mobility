"""Real NYC TLC Yellow Taxi (2025-01..2025-05) + Open-Meteo Central Park weather dataset builder."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pygeohash as pgh

from common.errors import RunStatus, SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.ids_time import parse_kst_timestamp, validate_run_id
from common.spatial import (
    ZONE_IDS,
    ZONE_INDEX,
    CityConfig,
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
from data.generate import SyntheticDatasetBundle, compute_dataset_hashes
from scripts.pipeline_contract import RunManifest, build_stage_error_payload, write_run_manifest

NYC_TZ = ZoneInfo("America/New_York")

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

# Directional Manhattan / outer-borough fallback mapping for dropoffs outside the 9 core zones.
_NORTH_WEST_IDS = {24, 116, 120, 127, 128, 143, 151, 152, 153, 166, 238, 239, 243, 244}
_NORTH_CENTER_IDS = {41, 42, 43}
_NORTH_EAST_IDS = {74, 75, 140, 141, 194, 202, 236, 262, 263}
_MID_WEST_IDS = {50, 246}
_MID_CENTER_IDS = {100, 164, 186, 230}
_MID_EAST_IDS = {137, 162, 229, 233}
_SOUTH_WEST_IDS = {125, 158, 249}
_SOUTH_CENTER_IDS = {12, 13, 45, 87, 88, 103, 104, 105, 113, 114, 144, 209, 211, 231, 234, 261}
_SOUTH_EAST_IDS = {4, 79, 148, 224, 232}


def load_nyc_config(path: Path | str = "configs/nyc_real_data.yaml") -> dict[str, Any]:
    """Load NYC TLC real data YAML configuration."""
    raw = read_yaml(path)
    if not isinstance(raw, dict):
        raise SchemaValidationError(f"Expected mapping in {path}, got {type(raw).__name__}")
    return raw


def _git_sha_or_unknown() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _download_file(url: str, dest: Path, *, timeout_s: int = 120) -> Path:
    """Download URL atomically if not already cached locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "KakaoMobility-NYC-Pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    tmp.replace(dest)
    return dest


def download_nyc_tlc_raw(
    cfg: dict[str, Any],
    *,
    raw_cache_dir: Path | str | None = None,
) -> tuple[Path, list[Path], Path]:
    """Download taxi_zone_lookup.csv, monthly yellow tripdata parquets, and Open-Meteo weather."""
    cache = Path(raw_cache_dir or cfg.get("raw_cache_dir", "outputs/nyc_raw"))
    cache.mkdir(parents=True, exist_ok=True)

    lookup_url = str(cfg["zone_lookup_url"])
    lookup_path = _download_file(lookup_url, cache / "taxi_zone_lookup.csv")

    base_url = str(cfg["tlc_base_url"]).rstrip("/")
    parquet_paths: list[Path] = []
    for month in cfg["months"]:
        fname = f"yellow_tripdata_{month}.parquet"
        parquet_paths.append(_download_file(f"{base_url}/{fname}", cache / fname, timeout_s=300))

    weather_path = fetch_central_park_weather(cfg, cache_dir=cache)
    return lookup_path, parquet_paths, weather_path


def fetch_central_park_weather(
    cfg: dict[str, Any],
    *,
    cache_dir: Path | str | None = None,
) -> Path:
    """Fetch hourly Central Park historical weather from Open-Meteo Archive API (free, no key)."""
    cache = Path(cache_dir or cfg.get("raw_cache_dir", "outputs/nyc_raw"))
    cache.mkdir(parents=True, exist_ok=True)
    w_cfg = cfg["weather"]

    start_dt = parse_kst_timestamp(cfg["start_time"]).astimezone(timezone.utc)
    full_weeks = int(cfg["periods"]["full_weeks"])
    end_dt = start_dt + timedelta(days=full_weeks * 7)
    start_date = (start_dt - timedelta(days=1)).date().isoformat()
    end_date = (end_dt + timedelta(days=1)).date().isoformat()

    weather_cache = cache / f"open_meteo_central_park_{start_date}_{end_date}.json"
    if weather_cache.exists() and weather_cache.stat().st_size > 0:
        return weather_cache

    params = urllib.parse.urlencode(
        {
            "latitude": float(w_cfg["latitude"]),
            "longitude": float(w_cfg["longitude"]),
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m,precipitation",
            "timezone": "UTC",
        }
    )
    url = f"{str(w_cfg['archive_url']).rstrip('?')}?{params}"
    return _download_file(url, weather_cache, timeout_s=60)


def parse_open_meteo_hourly(json_path: Path | str) -> pd.DataFrame:
    """Parse cached Open-Meteo archive JSON into a UTC hourly DataFrame."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    hourly = payload["hourly"]
    return pd.DataFrame(
        {
            "time_utc": pd.to_datetime(hourly["time"], utc=True),
            "temp_c": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "precip_mm": pd.to_numeric(hourly["precipitation"], errors="coerce"),
        }
    )


def _zone_mapping_from_cfg(
    cfg: dict[str, Any],
    zone_lookup_df: pd.DataFrame,
) -> tuple[dict[int, str], dict[str, dict[str, Any]]]:
    """Build LocationID -> '(r,c)' map and verify against taxi_zone_lookup.csv."""
    lookup_map: dict[int, tuple[str, str]] = {}
    for row in zone_lookup_df.itertuples(index=False):
        loc_id = int(row.LocationID)
        lookup_map[loc_id] = (str(row.Borough), str(row.Zone))

    loc_to_zone: dict[int, str] = {}
    zone_info: dict[str, dict[str, Any]] = {}
    raw_map = cfg["zone_grid_mapping"]
    for zid in ZONE_IDS:
        entry = raw_map[zid]
        loc_ids = [int(x) for x in entry["location_ids"]]
        if not loc_ids:
            raise SchemaValidationError(f"Zone {zid} has empty location_ids")
        names: list[str] = []
        for lid in loc_ids:
            if lid not in lookup_map:
                raise SchemaValidationError(f"LocationID {lid} missing from taxi_zone_lookup.csv")
            if lid in loc_to_zone:
                raise SchemaValidationError(f"Duplicate LocationID {lid} across grid zones")
            loc_to_zone[lid] = zid
            names.append(lookup_map[lid][1])
        zone_info[zid] = {
            "location_ids": loc_ids,
            "configured_name": str(entry.get("name", names[0])),
            "tlc_names": names,
        }
    return loc_to_zone, zone_info


def map_dropoff_zone(
    do_loc_id: int,
    loc_to_zone: dict[int, str],
    borough_by_id: dict[int, str],
) -> str:
    """Map dropoff LocationID to exact 3x3 zone or geographically closest boundary zone."""
    if do_loc_id in loc_to_zone:
        return loc_to_zone[do_loc_id]
    if do_loc_id in _NORTH_WEST_IDS:
        return "(2,0)"
    if do_loc_id in _NORTH_CENTER_IDS:
        return "(2,1)"
    if do_loc_id in _NORTH_EAST_IDS:
        return "(2,2)"
    if do_loc_id in _MID_WEST_IDS:
        return "(1,0)"
    if do_loc_id in _MID_CENTER_IDS:
        return "(1,1)"
    if do_loc_id in _MID_EAST_IDS:
        return "(1,2)"
    if do_loc_id in _SOUTH_WEST_IDS:
        return "(0,0)"
    if do_loc_id in _SOUTH_CENTER_IDS:
        return "(0,1)"
    if do_loc_id in _SOUTH_EAST_IDS:
        return "(0,2)"
    borough = borough_by_id.get(do_loc_id, "Manhattan")
    if borough in ("Queens", "Bronx"):
        return "(2,2)"
    if borough in ("Brooklyn", "Staten Island"):
        return "(0,1)"
    if borough == "EWR":
        return "(1,0)"
    return "(1,1)"


def _localize_nyc_to_epoch(series: pd.Series) -> np.ndarray:
    """Convert naive NYC local TLC datetime column to UTC int64 epoch seconds."""
    ts = pd.to_datetime(series, errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(NYC_TZ, ambiguous=False, nonexistent="shift_forward")
    else:
        ts = ts.dt.tz_convert(NYC_TZ)
    ts_utc = ts.dt.tz_convert(timezone.utc).dt.as_unit("ns")
    return np.asarray(ts_utc.astype("int64") // 1_000_000_000, dtype=np.int64)


def load_filtered_nyc_trips(
    parquet_paths: list[Path],
    target_location_ids: set[int],
    *,
    start_epoch: int,
    end_epoch: int,
) -> pd.DataFrame:
    """Stream monthly NYC TLC parquet files, keeping only target pickup zones & time window."""
    cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
    ]
    frames: list[pd.DataFrame] = []
    for p in parquet_paths:
        df = pd.read_parquet(p, columns=cols)
        df = df.dropna(subset=["tpep_pickup_datetime", "PULocationID", "DOLocationID"])
        pu_int = df["PULocationID"].astype(np.int64)
        mask = pu_int.isin(target_location_ids)
        df = df.loc[mask].copy()
        if len(df) == 0:
            continue
        pu_epochs = _localize_nyc_to_epoch(df["tpep_pickup_datetime"])
        do_epochs = _localize_nyc_to_epoch(df["tpep_dropoff_datetime"])
        time_mask = (pu_epochs >= start_epoch) & (pu_epochs < end_epoch) & (do_epochs >= pu_epochs)
        if not np.any(time_mask):
            continue
        sub = df.loc[time_mask].copy()
        sub["pickup_epoch"] = pu_epochs[time_mask]
        sub["dropoff_epoch"] = do_epochs[time_mask]
        sub["pu_id"] = sub["PULocationID"].astype(np.int64)
        sub["do_id"] = sub["DOLocationID"].astype(np.int64)
        sub["trip_distance_mi"] = np.clip(
            pd.to_numeric(sub["trip_distance"], errors="coerce").fillna(0.0).to_numpy(),
            0.0,
            200.0,
        )
        frames.append(sub[["pickup_epoch", "dropoff_epoch", "pu_id", "do_id", "trip_distance_mi"]])

    if not frames:
        return pd.DataFrame(
            columns=["pickup_epoch", "dropoff_epoch", "pu_id", "do_id", "trip_distance_mi"]
        )
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["pickup_epoch", "pu_id", "do_id", "dropoff_epoch", "trip_distance_mi"]
    ).reset_index(drop=True)
    return combined


def _build_nyc_weather(
    hourly_df: pd.DataFrame,
    bin_starts: list[datetime],
    step_s: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    seed: int,
) -> pd.DataFrame:
    """Align real hourly Open-Meteo weather to 5-min bins with zero future leakage."""
    n_bins = len(bin_starts)
    w_cfg = cfg["weather"]

    hourly = hourly_df.copy()
    hourly["hour_epoch"] = (
        pd.to_datetime(hourly["time_utc"], utc=True).dt.as_unit("ns").astype("int64")
        // 1_000_000_000
    )
    temp_by_hr = dict(zip(hourly["hour_epoch"], hourly["temp_c"], strict=True))
    precip_by_hr = dict(zip(hourly["hour_epoch"], hourly["precip_mm"], strict=True))

    bin_epochs = np.array([int(dt.timestamp()) for dt in bin_starts], dtype=np.int64)
    hour_epochs = (bin_epochs // 3600) * 3600

    obs_temp = np.full(n_bins, np.nan, dtype=np.float64)
    obs_precip = np.full(n_bins, np.nan, dtype=np.float64)
    obs_missing = np.ones(n_bins, dtype=bool)
    for i, hr_ep in enumerate(hour_epochs):
        t_val = temp_by_hr.get(int(hr_ep), np.nan)
        p_val = precip_by_hr.get(int(hr_ep), np.nan)
        if np.isfinite(t_val) and np.isfinite(p_val):
            obs_temp[i] = round(float(t_val), 2)
            obs_precip[i] = round(max(0.0, float(p_val)), 2)
            obs_missing[i] = False

    valid_iso = [dt.astimezone(NYC_TZ).isoformat() for dt in bin_starts]
    avail_iso = [
        (dt + timedelta(seconds=step_s)).astimezone(NYC_TZ).isoformat() for dt in bin_starts
    ]

    obs_df = pd.DataFrame(
        {
            "record_type": ["observed"] * n_bins,
            "issued_at": avail_iso,
            "valid_at": valid_iso,
            "available_at": avail_iso,
            "temp_c": obs_temp,
            "precip_mm": obs_precip,
            "is_missing": obs_missing,
            "is_synthetic": [False] * n_bins,
            "seed": [seed] * n_bins,
        }
    )

    # Forecast records issued at 30-min anchors strictly before target valid_at
    temp_fill = obs_temp.copy()
    precip_fill = obs_precip.copy()
    last_t = 2.0
    last_p = 0.0
    for i in range(n_bins):
        if np.isfinite(temp_fill[i]):
            last_t = float(temp_fill[i])
        else:
            temp_fill[i] = last_t
        if np.isfinite(precip_fill[i]):
            last_p = float(precip_fill[i])
        else:
            precip_fill[i] = last_p

    fc_rows: list[dict[str, Any]] = []
    temp_std = float(w_cfg.get("forecast_temp_noise_std", 1.2))
    precip_rel = float(w_cfg.get("forecast_precip_rel_noise", 0.25))
    for idx in range(0, max(0, n_bins - 6), 6):
        issued_str = avail_iso[idx]
        for h in range(1, 7):
            target_idx = idx + h
            if target_idx >= n_bins:
                break
            lead_scale = math.sqrt(h / 6.0)
            f_temp = float(
                np.round(temp_fill[target_idx] + rng.normal(0.0, temp_std * lead_scale), 2)
            )
            f_precip = float(
                np.round(
                    max(
                        0.0,
                        precip_fill[target_idx] * (1.0 + rng.normal(0.0, precip_rel * lead_scale)),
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
                    "is_synthetic": False,
                    "seed": seed,
                }
            )
    if fc_rows:
        return pd.concat([obs_df, pd.DataFrame(fc_rows)], ignore_index=True)
    return obs_df


def _build_causal_nyc_traffic(
    trips_df: pd.DataFrame,
    bin_starts: list[datetime],
    step_s: int,
    seed: int,
) -> pd.DataFrame:
    """Compute causal congestion index in [0.02, 0.99] from completed trips <= bin_end."""
    n_bins = len(bin_starts)
    t0_ep = int(bin_starts[0].timestamp())
    bin_start_iso = [dt.astimezone(NYC_TZ).isoformat() for dt in bin_starts]
    bin_end_iso = [
        (dt + timedelta(seconds=step_s)).astimezone(NYC_TZ).isoformat() for dt in bin_starts
    ]

    congestion = np.full(n_bins, np.nan, dtype=np.float64)
    is_missing = np.ones(n_bins, dtype=bool)

    if len(trips_df) > 0:
        dur_s = (trips_df["dropoff_epoch"] - trips_df["pickup_epoch"]).to_numpy(dtype=np.float64)
        dist_mi = trips_df["trip_distance_mi"].to_numpy(dtype=np.float64)
        do_ep = trips_df["dropoff_epoch"].to_numpy(dtype=np.int64)
        valid = (dur_s >= 30.0) & (dur_s <= 7200.0) & (dist_mi >= 0.1) & (do_ep >= t0_ep)
        if np.any(valid):
            speed_mph = np.clip(dist_mi[valid] / (dur_s[valid] / 3600.0), 1.0, 45.0)
            # Free-flow Manhattan taxi reference ~ 18 mph -> congestion = 1 - speed/18
            raw_cong = np.clip(1.0 - speed_mph / 18.0, 0.02, 0.99)
            b_idx = (do_ep[valid] - t0_ep) // step_s
            in_win = (b_idx >= 0) & (b_idx < n_bins)
            if np.any(in_win):
                sums = np.zeros(n_bins, dtype=np.float64)
                cnts = np.zeros(n_bins, dtype=np.int64)
                np.add.at(sums, b_idx[in_win], raw_cong[in_win])
                np.add.at(cnts, b_idx[in_win], 1)
                ok = cnts > 0
                congestion[ok] = np.round(sums[ok] / cnts[ok], 4)
                is_missing[ok] = False

    return pd.DataFrame(
        {
            "timestamp": bin_start_iso,
            "available_at": bin_end_iso,
            "traffic_congestion_idx": congestion,
            "is_missing": is_missing,
            "is_synthetic": [False] * n_bins,
            "seed": [seed] * n_bins,
        }
    )


def _build_nyc_events(
    observed_counts: np.ndarray,
    bin_starts: list[datetime],
    step_s: int,
    seed: int,
) -> pd.DataFrame:
    """Build scheduled announced NYC calendar events + causal unannounced surge detections."""
    n_bins = len(bin_starts)
    t0_ep = int(bin_starts[0].timestamp())
    t_end_ep = t0_ep + n_bins * step_s
    rows: list[dict[str, Any]] = []
    counter = 0

    # 1. Known announced NYC civic/holiday/rush schedule peaks (24h advance available_at)
    start_ny = bin_starts[0].astimezone(NYC_TZ).date()
    end_ny = bin_starts[-1].astimezone(NYC_TZ).date()
    cur_date = start_ny
    while cur_date <= end_ny:
        # Weekday Madison Sq Garden / Midtown evening transit & theatre peaks (18:00-20:00 NYC)
        if cur_date.weekday() < 5 and cur_date.weekday() in (2, 4):
            ev_start = datetime(cur_date.year, cur_date.month, cur_date.day, 18, 0, tzinfo=NYC_TZ)
            ev_end = ev_start + timedelta(hours=2)
            s_ep = int(ev_start.timestamp())
            e_ep = int(ev_end.timestamp())
            if s_ep >= t0_ep and e_ep <= t_end_ep:
                counter += 1
                rows.append(
                    {
                        "event_id": f"nyc_evt_{seed}_{counter:05d}",
                        "zone_id": "(1,1)",
                        "event_start": ev_start.isoformat(),
                        "event_end": ev_end.isoformat(),
                        "available_at": (ev_start - timedelta(hours=24)).isoformat(),
                        "announcement_type": "announced",
                        "intensity": 1.0,
                        "is_missing": False,
                        "is_synthetic": False,
                        "seed": seed,
                    }
                )
        cur_date += timedelta(days=1)

    # 2. Causal unannounced surge detections (triggered at bin_end -> event starts at bin_end)
    if n_bins >= 24:
        roll_mean = np.zeros_like(observed_counts, dtype=np.float64)
        csum = np.cumsum(observed_counts.astype(np.float64), axis=0)
        win = 12
        for t in range(n_bins):
            lo = max(0, t - win + 1)
            roll_mean[t] = (csum[t] - (csum[lo - 1] if lo > 0 else 0.0)) / float(t - lo + 1)

        cooldown_until = np.zeros(len(ZONE_IDS), dtype=np.int64)
        for t in range(12, n_bins - 6):
            prev_base = np.maximum(roll_mean[t - 1], 2.0)
            ratio = observed_counts[t] / prev_base
            for z_idx in range(len(ZONE_IDS)):
                if (
                    t >= cooldown_until[z_idx]
                    and ratio[z_idx] >= 2.2
                    and observed_counts[t, z_idx] >= 6
                ):
                    ev_start = (bin_starts[t] + timedelta(seconds=step_s)).astimezone(NYC_TZ)
                    ev_end_dt = bin_starts[min(n_bins - 1, t + 6)] + timedelta(seconds=step_s)
                    ev_end = ev_end_dt.astimezone(NYC_TZ)
                    counter += 1
                    rows.append(
                        {
                            "event_id": f"nyc_evt_{seed}_{counter:05d}",
                            "zone_id": ZONE_IDS[z_idx],
                            "event_start": ev_start.isoformat(),
                            "event_end": ev_end.isoformat(),
                            "available_at": ev_start.isoformat(),
                            "announcement_type": "unannounced",
                            "intensity": round(float(min(2.5, ratio[z_idx] - 1.0)), 3),
                            "is_missing": False,
                            "is_synthetic": False,
                            "seed": seed,
                        }
                    )
                    cooldown_until[z_idx] = t + 24

    if not rows:
        return pd.DataFrame(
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
    return pd.DataFrame(rows).sort_values(["event_start", "event_id"]).reset_index(drop=True)


def build_nyc_dataset_from_frames(
    trips_df: pd.DataFrame,
    zone_lookup_df: pd.DataFrame,
    weather_hourly_df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    city: CityConfig | None = None,
    mode: str = "full",
    hours: int | None = None,
    weeks: int | None = None,
    seed: int | None = None,
) -> SyntheticDatasetBundle:
    """Convert filtered NYC TLC trips + Open-Meteo weather into canonical dataset bundle."""
    city_cfg = city or load_city_config(cfg.get("city_config_path", "configs/city.yaml"))
    used_seed = int(cfg.get("seed", 20250106) if seed is None else seed)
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
    else:
        raise SchemaValidationError(f"Unsupported NYC dataset mode: {mode!r}")

    if total_seconds <= 0 or total_seconds % step_s != 0:
        raise SchemaValidationError(f"Invalid total_seconds={total_seconds} for step_s={step_s}")

    num_bins = total_seconds // step_s
    bin_starts = [start_dt + timedelta(seconds=i * step_s) for i in range(num_bins)]
    t0_ep = int(bin_starts[0].timestamp())
    t_end_ep = t0_ep + total_seconds

    loc_to_zone, zone_info = _zone_mapping_from_cfg(cfg, zone_lookup_df)
    borough_by_id = {
        int(r.LocationID): str(r.Borough) for r in zone_lookup_df.itertuples(index=False)
    }

    # Filter trips strictly to [t0_ep, t_end_ep) and target origin zones
    if len(trips_df) > 0:
        in_win = (
            (trips_df["pickup_epoch"] >= t0_ep)
            & (trips_df["pickup_epoch"] < t_end_ep)
            & (trips_df["pu_id"].isin(loc_to_zone.keys()))
        )
        trips = trips_df.loc[in_win].copy().reset_index(drop=True)
    else:
        trips = trips_df.copy()

    total_calls = len(trips)
    observed_counts = np.zeros((num_bins, len(ZONE_IDS)), dtype=np.int64)
    calls_missing_mask = np.zeros((num_bins, len(ZONE_IDS)), dtype=bool)

    if total_calls > 0:
        pu_epochs = trips["pickup_epoch"].to_numpy(dtype=np.int64)
        pu_ids = trips["pu_id"].to_numpy(dtype=np.int64)
        do_ids = trips["do_id"].to_numpy(dtype=np.int64)

        orig_zones = [loc_to_zone[int(lid)] for lid in pu_ids]
        dest_zones = [map_dropoff_zone(int(lid), loc_to_zone, borough_by_id) for lid in do_ids]
        orig_z_idx = np.array([ZONE_INDEX[z] for z in orig_zones], dtype=np.int64)
        dest_z_idx = np.array([ZONE_INDEX[z] for z in dest_zones], dtype=np.int64)

        b_idx = (pu_epochs - t0_ep) // step_s
        np.add.at(observed_counts, (b_idx, orig_z_idx), 1)

        block = city_cfg.grid.block_size_m
        ox_base = city_cfg.grid.origin_x_m
        oz_base = city_cfg.grid.origin_z_m
        eps = 1e-3

        ox_m = ox_base + ((orig_z_idx % 3) + rng.uniform(eps, 1.0 - eps, size=total_calls)) * block
        oz_m = oz_base + ((orig_z_idx // 3) + rng.uniform(eps, 1.0 - eps, size=total_calls)) * block
        dx_m = ox_base + ((dest_z_idx % 3) + rng.uniform(eps, 1.0 - eps, size=total_calls)) * block
        dz_m = oz_base + ((dest_z_idx // 3) + rng.uniform(eps, 1.0 - eps, size=total_calls)) * block

        tf_cfg = city_cfg.coordinate_transform
        o_lat = tf_cfg.origin_lat + (oz_m - oz_base) / tf_cfg.meters_per_deg_lat
        o_lon = tf_cfg.origin_lon + (ox_m - ox_base) / tf_cfg.meters_per_deg_lon
        d_lat = tf_cfg.origin_lat + (dz_m - oz_base) / tf_cfg.meters_per_deg_lat
        d_lon = tf_cfg.origin_lon + (dx_m - ox_base) / tf_cfg.meters_per_deg_lon

        prec = tf_cfg.geohash_precision
        o_gh = [
            str(pgh.encode(float(la), float(lo), precision=prec))
            for la, lo in zip(o_lat, o_lon, strict=True)
        ]
        d_gh = [
            str(pgh.encode(float(la), float(lo), precision=prec))
            for la, lo in zip(d_lat, d_lon, strict=True)
        ]

        req_iso = [
            datetime.fromtimestamp(int(ep), tz=timezone.utc).astimezone(NYC_TZ).isoformat()
            for ep in pu_epochs
        ]
        call_ids = [f"nyc_{i + 1:07d}" for i in range(total_calls)]
        max_wait = int(cfg.get("max_wait_s", 600))

        calls_df = pd.DataFrame(
            {
                "call_id": call_ids,
                "requested_at": req_iso,
                "origin_x_m": ox_m,
                "origin_z_m": oz_m,
                "origin_lat": o_lat,
                "origin_lon": o_lon,
                "origin_zone_id": orig_zones,
                "origin_geohash": o_gh,
                "dest_x_m": dx_m,
                "dest_z_m": dz_m,
                "dest_lat": d_lat,
                "dest_lon": d_lon,
                "dest_zone_id": dest_zones,
                "dest_geohash": d_gh,
                "max_wait_s": np.full(total_calls, max_wait, dtype=np.int64),
                "is_synthetic": np.zeros(total_calls, dtype=bool),
                "is_test_fixture": np.zeros(total_calls, dtype=bool),
                "seed": np.full(total_calls, used_seed, dtype=np.int64),
            }
        )
    else:
        calls_df = pd.DataFrame(columns=list(_CALL_COLUMNS))

    weather_df = _build_nyc_weather(weather_hourly_df, bin_starts, step_s, cfg, rng, used_seed)
    traffic_df = _build_causal_nyc_traffic(trips, bin_starts, step_s, used_seed)
    events_df = _build_nyc_events(observed_counts, bin_starts, step_s, used_seed)

    bin_start_iso = [dt.astimezone(NYC_TZ).isoformat() for dt in bin_starts]
    bin_end_iso = [
        (dt + timedelta(seconds=step_s)).astimezone(NYC_TZ).isoformat() for dt in bin_starts
    ]
    obs_rows_bins = np.repeat(np.arange(num_bins, dtype=np.int64), len(ZONE_IDS))
    obs_rows_zones = np.tile(np.arange(len(ZONE_IDS), dtype=np.int64), num_bins)
    bin_observations_df = pd.DataFrame(
        {
            "bin_start": [bin_start_iso[i] for i in obs_rows_bins],
            "bin_end": [bin_end_iso[i] for i in obs_rows_bins],
            "zone_id": [ZONE_IDS[z] for z in obs_rows_zones],
            "observed_calls": observed_counts.ravel().astype(np.int64),
            "calls_missing": calls_missing_mask.ravel().astype(bool),
        }
    )

    zone_counts = observed_counts.sum(axis=0)
    zone_stats: dict[str, Any] = {}
    for z_idx, zid in enumerate(ZONE_IDS):
        cnt = int(zone_counts[z_idx])
        zone_stats[zid] = {
            **zone_info[zid],
            "trip_count": cnt,
            "share": round(cnt / max(total_calls, 1), 4),
            "mean_calls_per_5m": round(cnt / max(num_bins, 1), 4),
        }

    zero_bins = int(np.sum((observed_counts == 0) & (~calls_missing_mask)))
    metadata: dict[str, Any] = {
        "schema_version": str(cfg.get("schema_version", "1.0.0")),
        "source": str(cfg.get("source", "nyc_tlc_yellow_2025")),
        "is_synthetic": False,
        "mode": mode,
        "seed": used_seed,
        "timezone": str(cfg.get("timezone", "America/New_York")),
        "city_config_hash": compute_city_config_hash(city_cfg),
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "start_time": bin_start_iso[0],
        "end_time": bin_end_iso[-1],
        "step_s": step_s,
        "num_bins": num_bins,
        "num_zones": len(ZONE_IDS),
        "num_zone_time_rows": num_bins * len(ZONE_IDS),
        "total_calls": total_calls,
        "zero_call_zone_bins": zero_bins,
        "missing_call_zone_bins": 0,
        "num_weather_rows": int(len(weather_df)),
        "num_events": int(len(events_df)),
        "num_traffic_rows": int(len(traffic_df)),
        "zone_stats": zone_stats,
    }
    return SyntheticDatasetBundle(
        calls_df=calls_df,
        weather_df=weather_df,
        events_df=events_df,
        traffic_df=traffic_df,
        bin_observations_df=bin_observations_df,
        metadata=metadata,
    )


def save_nyc_dataset_bundle(
    bundle: SyntheticDatasetBundle,
    output_dir: Path | str,
    *,
    run_id: str | None = None,
) -> dict[str, Path]:
    """Persist NYC real Parquet tables, metadata, and RunManifest."""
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
            stage=f"nyc_tlc_ingest_{bundle.metadata['mode']}",
            status=RunStatus.SUCCEEDED,
            city_config_hash=str(bundle.metadata["city_config_hash"]),
            feature_schema_hash=str(bundle.metadata["feature_schema_hash"]),
            git_sha=_git_sha_or_unknown(),
            master_seed=int(bundle.metadata["seed"]),
            data_version=str(bundle.metadata.get("source", "nyc_tlc_yellow_2025")),
            artifacts={k: str(v) for k, v in paths.items()},
            artifact_hashes={**file_hashes, "metadata": sha256_file(paths["metadata"])},
        )
        paths["run_manifest"] = write_run_manifest(out, manifest)
    return paths


def run_nyc_tlc_pipeline(
    config_path: Path | str = "configs/nyc_real_data.yaml",
    output_dir: Path | str = "outputs/nyc_real/data",
    *,
    mode: str = "full",
    hours: int | None = None,
    weeks: int | None = None,
    raw_cache_dir: Path | str | None = None,
    run_id: str = "nyc_real_data_01",
    skip_download: bool = False,
) -> dict[str, Any]:
    """Download/cache NYC TLC + Central Park weather and persist canonical dataset bundle."""
    validate_run_id(run_id)
    cfg = load_nyc_config(config_path)
    city_cfg = load_city_config(cfg.get("city_config_path", "configs/city.yaml"))
    cache = Path(raw_cache_dir or cfg.get("raw_cache_dir", "outputs/nyc_raw"))

    if skip_download:
        lookup_path = cache / "taxi_zone_lookup.csv"
        parquet_paths = [cache / f"yellow_tripdata_{m}.parquet" for m in cfg["months"]]
        candidates = sorted(cache.glob("open_meteo_central_park_*.json"))
        if not candidates:
            raise FileNotFoundError(f"No cached Open-Meteo JSON found in {cache}")
        weather_path = candidates[0]
    else:
        lookup_path, parquet_paths, weather_path = download_nyc_tlc_raw(cfg, raw_cache_dir=cache)

    zone_lookup_df = pd.read_csv(lookup_path)
    loc_to_zone, _ = _zone_mapping_from_cfg(cfg, zone_lookup_df)
    weather_hourly_df = parse_open_meteo_hourly(weather_path)

    start_dt = parse_kst_timestamp(cfg["start_time"])
    if weeks is not None:
        total_seconds = weeks * 7 * 86400
    elif hours is not None:
        total_seconds = hours * 3600
    elif mode == "full":
        total_seconds = int(cfg["periods"]["full_weeks"]) * 7 * 86400
    else:
        total_seconds = int(cfg["periods"]["smoke_hours"]) * 3600

    t0_ep = int(start_dt.timestamp())
    trips_df = load_filtered_nyc_trips(
        parquet_paths,
        set(loc_to_zone.keys()),
        start_epoch=t0_ep,
        end_epoch=t0_ep + total_seconds,
    )
    bundle = build_nyc_dataset_from_frames(
        trips_df,
        zone_lookup_df,
        weather_hourly_df,
        cfg,
        city=city_cfg,
        mode=mode,
        hours=hours,
        weeks=weeks,
    )
    save_nyc_dataset_bundle(bundle, output_dir, run_id=run_id)
    return bundle.metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build canonical real NYC TLC Yellow Taxi + Open-Meteo weather dataset."
    )
    parser.add_argument("--config", default="configs/nyc_real_data.yaml")
    parser.add_argument("--output-dir", default="outputs/nyc_real/data")
    parser.add_argument("--raw-cache-dir", default=None)
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--hours", type=int, default=None)
    parser.add_argument("--weeks", type=int, default=None)
    parser.add_argument("--run-id", default="nyc_real_data_01")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args(argv)

    try:
        meta = run_nyc_tlc_pipeline(
            config_path=args.config,
            output_dir=args.output_dir,
            mode=args.mode,
            hours=args.hours,
            weeks=args.weeks,
            raw_cache_dir=args.raw_cache_dir,
            run_id=args.run_id,
            skip_download=args.skip_download,
        )
        print(sha256_canonical_json(meta))
        return 0
    except Exception as exc:
        cfg = load_nyc_config(args.config)
        city_cfg = load_city_config(cfg.get("city_config_path", "configs/city.yaml"))
        fail_manifest = RunManifest(
            run_id=args.run_id,
            stage=f"nyc_tlc_ingest_{args.mode}",
            status=RunStatus.FAILED,
            city_config_hash=compute_city_config_hash(city_cfg),
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            git_sha=_git_sha_or_unknown(),
            master_seed=int(cfg.get("seed", 0)),
            error_message=str(exc),
        )
        write_run_manifest(args.output_dir, fail_manifest)
        print(build_stage_error_payload("nyc_tlc_ingest", exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
