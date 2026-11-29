"""Closed-loop A/B/C experiment runner supporting synthetic & real NYC TLC test-split windows.

Runs paired multi-seed A/B/C policy comparisons across:
- 6 scenarios x N seeds x Policies A/B/C
- Driver-response sensitivity sweep (none / low / medium / high)
- Supply sensitivity sweep (e.g., 2, 3, 5 or 3, 5, 10 taxis)
- Representative replay JSONL exports for Mac Unity visual verification

Strictly uses trained CheckpointForecastProvider (is_test_fixture=False) and fails
closed if a fixture provider is detected or any run fails.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import multiprocessing
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

from common.errors import RunStatus, SchemaValidationError
from common.features import (
    FEATURE_SCHEMA_HASH,
    HISTORY_WINDOW_STEPS,
    NUM_FEATURES,
    NUM_ZONES,
)
from common.ids_time import parse_kst_timestamp
from common.protocols import CallRecord, ForecastBatch, ForecastProvider
from common.rng import KeyedRandomContext
from common.spatial import (
    ZONE_INDEX,
    CityConfig,
    compute_city_config_hash,
    load_city_config,
)
from common.storage import read_json, read_parquet, sha256_file, write_json
from module1_simulation.engine.vehicles import ObstacleSpec
from module1_simulation.engine.world import TrafficWorld
from module2_preprocessing.pipeline import PreprocessingState, build_inference_tensor
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.driver_response import SensitivityLevel
from module4_dispatch.metrics import (
    DispatchKPIs,
    PairedComparisonResult,
    compute_cost_per_incremental_completed_ride,
    paired_difference_ci,
)
from module4_dispatch.policies import DispatchConfig, load_dispatch_config
from module4_dispatch.rl_value import ZoneValueNetwork, load_value_checkpoint
from module4_dispatch.runner import (
    PolicyName,
    ScenarioName,
    ScenarioSpec,
    SimulationRunResult,
    default_scenario_spec,
    generate_scenario_calls,
    override_scenario_duration,
    run_closed_loop,
)
from scripts.pipeline_contract import RunManifest, write_run_manifest

ALL_POLICIES: tuple[PolicyName, ...] = (
    "A_baseline",
    "B_reposition_zero_bonus",
    "C_dynamic_incentive",
)
ALL_POLICIES_WITH_RL: tuple[PolicyName, ...] = (
    "A_baseline",
    "B_reposition_zero_bonus",
    "C_dynamic_incentive",
    "D_rl_value_dispatch",
)

# 4-connected neighbors on 3x3 grid for neighbor_calls_mean feature
_NEIGHBOR_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        nr * 3 + nc
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        if 0 <= nr < 3 and 0 <= nc < 3
    )
    for r in range(3)
    for c in range(3)
)


class RealModelGuardProvider(ForecastProvider):
    """Wraps CheckpointForecastProvider and enforces non-fixture real model predictions."""

    def __init__(self, inner: CheckpointForecastProvider, *, demand_scale: float = 1.0) -> None:
        self.inner = inner
        self.demand_scale = float(demand_scale)
        self.call_count = 0

    @property
    def state(self) -> PreprocessingState:
        return self.inner.state

    @property
    def model_version(self) -> str:
        return self.inner.model_version

    @property
    def data_version(self) -> str:
        return self.inner.data_version

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Any | None = None,
    ) -> ForecastBatch:
        batch = self.inner.predict(as_of, history, known_external=known_external)
        if batch.is_test_fixture:
            raise SchemaValidationError(
                "Fixture forecast detected during G3/G4 closed-loop execution"
            )
        self.call_count += 1
        if self.demand_scale != 1.0:
            scaled = (batch.to_numpy().astype(np.float64) * self.demand_scale).tolist()
            return ForecastBatch(
                issued_at=batch.issued_at,
                predictions=scaled,
                step_s=batch.step_s,
                zone_order=batch.zone_order,
                model_version=batch.model_version,
                data_version=batch.data_version,
                feature_schema_hash=batch.feature_schema_hash,
                is_test_fixture=False,
            )
        return batch


def make_closed_loop_history_builder(
    scenario: ScenarioSpec,
    state: PreprocessingState,
) -> Callable[[datetime, TrafficWorld], np.ndarray[Any, np.dtype[np.float32]]]:
    """Build leak-free standardized [1, 24, 120] history tensors from TrafficWorld state.

    Uses strictly calls with requested_tick <= world.current_tick and scenario's known
    exogenous context (announced events, current rain, clock time). Unannounced events
    are NOT exposed before calls actually materialize in world.passengers.
    """
    step_s = state.step_s
    start_dt = parse_kst_timestamp(scenario.start_time)
    hotspot_idx = ZONE_INDEX[scenario.hotspot_zone]
    feature_tz = ZoneInfo(state.timezone)

    base_rate_per_bin = scenario.call_rate_per_min * (step_s / 60.0)
    pre_counts = np.full(
        NUM_ZONES,
        base_rate_per_bin * (1.0 - scenario.hotspot_share) / float(NUM_ZONES - 1),
        dtype=np.float32,
    )
    if not scenario.unannounced_event:
        pre_counts[hotspot_idx] = float(base_rate_per_bin * scenario.hotspot_share)
    else:
        pre_counts[:] = float(base_rate_per_bin / float(NUM_ZONES))

    temp_default = float(state.train_medians.get("temp_c", 18.0))
    congestion_base = float(state.train_medians.get("traffic_congestion_idx", 0.35))
    if scenario.weather_rain_mm > 0.0:
        congestion_base = min(1.0, congestion_base + 0.25)
    elif scenario.speed_scale < 1.0:
        congestion_base = min(1.0, congestion_base + 0.15)

    holidays = set(state.holidays)

    def _build(as_of_dt: datetime, world: TrafficWorld) -> np.ndarray[Any, np.dtype[np.float32]]:
        current_tick = world.current_tick
        elapsed_s = max(0, int((as_of_dt - start_dt).total_seconds()))
        completed_sim_bins = elapsed_s // step_s

        sim_bin_counts = np.zeros((max(1, completed_sim_bins + 1), NUM_ZONES), dtype=np.float32)
        for pax in world.passengers.values():
            if pax.requested_tick <= current_tick:
                pax_elapsed_s = pax.requested_tick * world.clock.tick_duration_s
                b_idx = pax_elapsed_s // step_s
                if 0 <= b_idx < sim_bin_counts.shape[0]:
                    z_idx = ZONE_INDEX[pax.call_record.origin_zone_id]
                    sim_bin_counts[b_idx, z_idx] += 1.0

        raw = np.zeros((1, HISTORY_WINDOW_STEPS, NUM_FEATURES), dtype=np.float32)
        series = np.zeros((HISTORY_WINDOW_STEPS, NUM_ZONES), dtype=np.float32)
        for h in range(HISTORY_WINDOW_STEPS):
            steps_back = HISTORY_WINDOW_STEPS - 1 - h
            sim_idx = completed_sim_bins - steps_back
            if sim_idx < 0:
                series[h] = pre_counts
            else:
                series[h] = sim_bin_counts[min(sim_idx, sim_bin_counts.shape[0] - 1)]

        for h in range(HISTORY_WINDOW_STEPS):
            steps_back = HISTORY_WINDOW_STEPS - 1 - h
            bin_dt = (as_of_dt - timedelta(seconds=steps_back * step_s)).astimezone(feature_tz)
            counts_h = series[h]

            for z_idx in range(NUM_ZONES):
                base_col = z_idx * 12
                c_now = float(counts_h[z_idx])
                c_lag1 = float(series[h - 1, z_idx]) if h >= 1 else float(pre_counts[z_idx])
                c_lag3 = float(series[h - 3, z_idx]) if h >= 3 else float(pre_counts[z_idx])
                c_lag6 = float(series[h - 6, z_idx]) if h >= 6 else float(pre_counts[z_idx])
                c_lag12 = float(series[h - 12, z_idx]) if h >= 12 else float(pre_counts[z_idx])
                ma6 = float(np.mean(series[max(0, h - 5) : h + 1, z_idx]))
                ma12 = float(np.mean(series[max(0, h - 11) : h + 1, z_idx]))
                nbr_mean = float(np.mean([counts_h[n] for n in _NEIGHBOR_INDICES[z_idx]]))
                evt_int = 1.0 if (scenario.announced_event and z_idx == hotspot_idx) else 0.0

                raw[0, h, base_col + 0] = c_now
                raw[0, h, base_col + 1] = 0.0
                raw[0, h, base_col + 2] = c_lag1
                raw[0, h, base_col + 3] = c_lag3
                raw[0, h, base_col + 4] = c_lag6
                raw[0, h, base_col + 5] = c_lag12
                raw[0, h, base_col + 6] = float(pre_counts[z_idx])
                raw[0, h, base_col + 7] = float(pre_counts[z_idx])
                raw[0, h, base_col + 8] = ma6
                raw[0, h, base_col + 9] = ma12
                raw[0, h, base_col + 10] = nbr_mean
                raw[0, h, base_col + 11] = evt_int

            hour_f = bin_dt.hour + bin_dt.minute / 60.0
            dow_f = float(bin_dt.weekday())
            g_off = NUM_ZONES * 12
            raw[0, h, g_off + 0] = math.sin(2.0 * math.pi * hour_f / 24.0)
            raw[0, h, g_off + 1] = math.cos(2.0 * math.pi * hour_f / 24.0)
            raw[0, h, g_off + 2] = math.sin(2.0 * math.pi * dow_f / 7.0)
            raw[0, h, g_off + 3] = math.cos(2.0 * math.pi * dow_f / 7.0)
            raw[0, h, g_off + 4] = 1.0 if bin_dt.weekday() >= 5 else 0.0
            raw[0, h, g_off + 5] = 1.0 if bin_dt.date().isoformat() in holidays else 0.0
            raw[0, h, g_off + 6] = temp_default
            raw[0, h, g_off + 7] = float(scenario.weather_rain_mm)
            raw[0, h, g_off + 8] = 0.0
            raw[0, h, g_off + 9] = congestion_base
            raw[0, h, g_off + 10] = 0.0
            raw[0, h, g_off + 11] = 0.0

        return state.transform_3d(raw)

    return _build


class _NYCRealTestContext:
    """Loaded real NYC TLC test-split tables for leak-free closed-loop benchmarking."""

    def __init__(self, nyc_data_dir: Path, city_config_path: Path | str) -> None:
        self.data_dir = nyc_data_dir
        self.city_config_path = city_config_path
        self.meta = read_json(nyc_data_dir / "metadata.json")
        self.tz = ZoneInfo(str(self.meta.get("timezone", "America/New_York")))
        self.calls_df = read_parquet(nyc_data_dir / "calls.parquet")
        self.weather_df = read_parquet(nyc_data_dir / "weather.parquet")
        self.events_df = read_parquet(nyc_data_dir / "events.parquet")
        self.traffic_df = read_parquet(nyc_data_dir / "traffic.parquet")
        bin_obs_path = nyc_data_dir / "bin_observations.parquet"
        self.bin_obs_df = read_parquet(bin_obs_path) if bin_obs_path.exists() else None

        # Precompute UTC epochs for fast causal slicing
        self.call_epochs = (
            pd.to_datetime(self.calls_df["requested_at"], utc=True)
            .dt.as_unit("ns")
            .astype("int64")
            // 1_000_000_000
        ).to_numpy()
        self.weather_epochs = (
            (
                pd.to_datetime(self.weather_df["valid_at"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
                // 1_000_000_000
            ).to_numpy()
            if len(self.weather_df) > 0 and "valid_at" in self.weather_df.columns
            else np.array([], dtype=np.int64)
        )
        self.traffic_epochs = (
            (
                pd.to_datetime(self.traffic_df["timestamp"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
                // 1_000_000_000
            ).to_numpy()
            if len(self.traffic_df) > 0 and "timestamp" in self.traffic_df.columns
            else np.array([], dtype=np.int64)
        )
        self.event_starts = (
            (
                pd.to_datetime(self.events_df["event_start"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
                // 1_000_000_000
            ).to_numpy()
            if len(self.events_df) > 0 and "event_start" in self.events_df.columns
            else np.array([], dtype=np.int64)
        )
        self.event_ends = (
            (
                pd.to_datetime(self.events_df["event_end"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
                // 1_000_000_000
            ).to_numpy()
            if len(self.events_df) > 0 and "event_end" in self.events_df.columns
            else np.array([], dtype=np.int64)
        )
        self.bin_obs_epochs = (
            (
                pd.to_datetime(self.bin_obs_df["bin_start"], utc=True)
                .dt.as_unit("ns")
                .astype("int64")
                // 1_000_000_000
            ).to_numpy()
            if self.bin_obs_df is not None
            and len(self.bin_obs_df) > 0
            and "bin_start" in self.bin_obs_df.columns
            else np.array([], dtype=np.int64)
        )
        self.start_dt = parse_kst_timestamp(str(self.meta["start_time"]))
        self.end_dt = parse_kst_timestamp(str(self.meta["end_time"]))
        total_bins = int(self.meta["num_bins"])
        step_s = int(self.meta.get("step_s", 300))
        # Last 3 weeks (or last 1/6 of dataset) is strictly the untouched test split
        test_bins = min(total_bins, max(12, 3 * 7 * 288)) if total_bins >= 36_288 else max(
            12, total_bins // 6
        )
        self.test_start_dt = self.end_dt - timedelta(seconds=test_bins * step_s)

        # Index rainy hours in test split from observed Open-Meteo weather
        obs_w = self.weather_df.loc[self.weather_df["record_type"] == "observed"].copy()
        w_ts = pd.to_datetime(obs_w["valid_at"], utc=True)
        test_utc = pd.Timestamp(self.test_start_dt).tz_convert("UTC")
        rain_w = obs_w.loc[(w_ts >= test_utc) & (obs_w["precip_mm"] > 0.0)]
        self.rain_timestamps = [parse_kst_timestamp(str(t)) for t in rain_w["valid_at"].tolist()]

    def select_window_and_calls(
        self,
        scenario_name: ScenarioName,
        *,
        seed: int,
        duration_s: int,
        demand_scale: float,
        num_taxis: int,
        state: PreprocessingState,
    ) -> tuple[ScenarioSpec, list[CallRecord], Callable[[datetime, TrafficWorld], np.ndarray]]:
        """Select a deterministic real NYC test-split 30m window + thinned CallRecords."""
        test_start_local = self.test_start_dt.astimezone(self.tz)
        test_end_local = self.end_dt.astimezone(self.tz)

        # Build candidate local dates inside test split
        days: list[datetime] = []
        cur = datetime(
            test_start_local.year, test_start_local.month, test_start_local.day, tzinfo=self.tz
        )
        while cur + timedelta(days=1) <= test_end_local:
            if cur >= test_start_local:
                days.append(cur)
            cur += timedelta(days=1)
        if not days:
            days = [test_start_local]

        weekdays = [d for d in days if d.weekday() < 5] or days
        weekends_nights = [d for d in days if d.weekday() in (4, 5)] or days

        rain_mm = 0.0
        speed_scale = 1.0
        obstacles: tuple[ObstacleSpec, ...] = ()
        if scenario_name == "normal":
            chosen = weekdays[seed % len(weekdays)]
            win_start = chosen.replace(hour=13, minute=30)
        elif scenario_name == "concentrated_demand":
            chosen = weekdays[seed % len(weekdays)]
            win_start = chosen.replace(hour=18, minute=0)
        elif scenario_name == "rain":
            if self.rain_timestamps:
                chosen_rain = self.rain_timestamps[seed % len(self.rain_timestamps)].astimezone(
                    self.tz
                )
                win_start = chosen_rain.replace(minute=0, second=0, microsecond=0)
            else:
                chosen = weekdays[seed % len(weekdays)]
                win_start = chosen.replace(hour=18, minute=0)
            rain_mm = 8.0
            speed_scale = 0.82
        elif scenario_name == "announced_event":
            chosen = weekdays[seed % len(weekdays)]
            win_start = chosen.replace(hour=8, minute=30)
        elif scenario_name == "unannounced_event":
            chosen = weekends_nights[seed % len(weekends_nights)]
            win_start = chosen.replace(hour=23, minute=0)
        elif scenario_name == "obstacle":
            chosen = weekdays[seed % len(weekdays)]
            win_start = chosen.replace(hour=17, minute=30)
            obstacles = (
                ObstacleSpec(
                    obstacle_id="obs_01",
                    asset_type="obs_kickboard",
                    edge_id="E_N1_0_to_N1_1",
                    offset_m=45.0,
                    lane_index=0,
                    length_m=4.0,
                    blocks_lane=True,
                ),
                ObstacleSpec(
                    obstacle_id="obs_02",
                    asset_type="road_cone_barrier",
                    edge_id="E_N2_2_to_N1_2",
                    offset_m=55.0,
                    lane_index=0,
                    length_m=5.0,
                    blocks_lane=True,
                ),
            )
        else:
            raise ValueError(f"Unknown scenario_name: {scenario_name!r}")

        if win_start < self.test_start_dt:
            win_start = self.test_start_dt
        if win_start + timedelta(seconds=duration_s) > self.end_dt:
            win_start = self.end_dt - timedelta(seconds=duration_s)

        win_start_ep = int(win_start.timestamp())
        win_end_ep = win_start_ep + duration_s
        mask = (self.call_epochs >= win_start_ep) & (self.call_epochs < win_end_ep)
        sub_df = self.calls_df.loc[mask].copy()

        # Deterministic thinning of real NYC calls to match 3x3 fleet scale
        rng = KeyedRandomContext(
            master_seed=seed, namespace=f"nyc_thin_{scenario_name}"
        ).generator_for(vehicle_id="nyc_calls", decision_tick=0, event_type="subsample")
        if len(sub_df) > 0 and demand_scale < 1.0:
            keep = rng.random(len(sub_df)) < demand_scale
            if not np.any(keep):
                keep[0] = True
            sub_df = sub_df.loc[keep].copy()

        calls: list[CallRecord] = []
        for row in sub_df.to_dict("records"):
            calls.append(
                CallRecord(
                    call_id=str(row["call_id"]),
                    requested_at=str(row["requested_at"]),
                    origin_x_m=float(row["origin_x_m"]),
                    origin_z_m=float(row["origin_z_m"]),
                    origin_lat=float(row["origin_lat"]),
                    origin_lon=float(row["origin_lon"]),
                    origin_zone_id=str(row["origin_zone_id"]),
                    origin_geohash=str(row["origin_geohash"]),
                    dest_x_m=float(row["dest_x_m"]),
                    dest_z_m=float(row["dest_z_m"]),
                    dest_lat=float(row["dest_lat"]),
                    dest_lon=float(row["dest_lon"]),
                    dest_zone_id=str(row["dest_zone_id"]),
                    dest_geohash=str(row["dest_geohash"]),
                    max_wait_s=int(row["max_wait_s"]),
                    is_synthetic=False,
                    is_test_fixture=False,
                    seed=int(row["seed"]),
                )
            )
        calls.sort(key=lambda c: (c.requested_at, c.call_id))

        # Pre-slice historical tables strictly to [win_start - 9d, win_end + 1d] for fast lookup
        hist_lo_ep = win_start_ep - 8 * 86400
        ext_lo_ep = win_start_ep - 9 * 86400
        ext_hi_ep = win_end_ep + 86400
        hist_calls = self.calls_df.loc[
            (self.call_epochs >= hist_lo_ep) & (self.call_epochs < win_end_ep)
        ].copy()
        hist_weather = (
            self.weather_df.loc[
                (self.weather_epochs >= ext_lo_ep) & (self.weather_epochs < ext_hi_ep)
            ].copy()
            if len(self.weather_epochs) > 0
            else self.weather_df
        )
        hist_traffic = (
            self.traffic_df.loc[
                (self.traffic_epochs >= ext_lo_ep) & (self.traffic_epochs < ext_hi_ep)
            ].copy()
            if len(self.traffic_epochs) > 0
            else self.traffic_df
        )
        hist_events = (
            self.events_df.loc[
                (self.event_ends >= ext_lo_ep) & (self.event_starts < ext_hi_ep)
            ].copy()
            if len(self.event_starts) > 0
            else self.events_df
        )
        hist_bin_obs = (
            self.bin_obs_df.loc[
                (self.bin_obs_epochs >= ext_lo_ep) & (self.bin_obs_epochs < ext_hi_ep)
            ].copy()
            if self.bin_obs_df is not None and len(self.bin_obs_epochs) > 0
            else self.bin_obs_df
        )

        spec = ScenarioSpec(
            name=scenario_name,
            start_time=win_start.isoformat(),
            duration_s=duration_s,
            call_rate_per_min=len(calls) / max(1.0, duration_s / 60.0),
            hotspot_zone="(1,1)",
            hotspot_share=0.35,
            weather_rain_mm=rain_mm,
            announced_event=(scenario_name == "announced_event"),
            unannounced_event=(scenario_name == "unannounced_event"),
            speed_scale=speed_scale,
            obstacles=obstacles,
            num_taxis=num_taxis,
        )

        def _real_history_builder(
            as_of_dt: datetime, world: TrafficWorld
        ) -> np.ndarray[Any, np.dtype[np.float32]]:
            del world
            return build_inference_tensor(
                as_of_dt,
                hist_calls,
                weather_df=hist_weather,
                events_df=hist_events,
                traffic_df=hist_traffic,
                bin_observations_df=hist_bin_obs,
                state=state,
                city_config_path=self.city_config_path,
                strict_raise_on_future=False,
            )

        return spec, calls, _real_history_builder


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _kpi_to_row(
    res: SimulationRunResult,
    *,
    sweep_group: str,
    sensitivity: str,
    num_taxis: int,
) -> dict[str, Any]:
    k = res.kpis
    return {
        "sweep_group": sweep_group,
        "run_id": res.run_id,
        "scenario": res.scenario_name,
        "sensitivity": sensitivity,
        "num_taxis": num_taxis,
        "policy": res.policy_name,
        "seed": res.master_seed,
        "total_calls": k.total_calls,
        "completed_count": k.completed_count,
        "completed_calls": k.completed_calls,
        "boarded_count": k.boarded_count,
        "abandoned_count": k.abandoned_count,
        "unserved_at_end_count": k.unserved_at_end_count,
        "unserved_rate": k.unserved_rate,
        "mean_dispatch_time_s": k.mean_dispatch_time_s,
        "p95_dispatch_time_s": k.p95_dispatch_time_s,
        "mean_wait_s": k.mean_wait_s,
        "p95_wait_s": k.p95_wait_s,
        "p99_wait_s": k.p99_wait_s,
        "wait_cap_s": k.wait_cap_s,
        "mean_pickup_distance_m": k.mean_pickup_distance_m,
        "p95_pickup_distance_m": k.p95_pickup_distance_m,
        "reposition_empty_distance_m": k.reposition_empty_distance_m,
        "empty_distance_m": k.empty_distance_m,
        "occupied_distance_m": k.occupied_distance_m,
        "total_taxi_distance_m": k.total_taxi_distance_m,
        "empty_distance_ratio": k.empty_distance_ratio,
        "deadhead_ratio": k.deadhead_ratio,
        "utilization": k.utilization,
        "busy_utilization": k.busy_utilization,
        "occupied_utilization": k.occupied_utilization,
        "mean_demand_per_zone": k.mean_demand_per_zone,
        "mean_supply_per_zone": k.mean_supply_per_zone,
        "mean_pressure": k.mean_pressure,
        "zone_shortage_std": k.zone_shortage_std,
        "total_incentive_cost": k.total_incentive_cost,
        "incentive_cost": k.incentive_cost,
        "incentive_reserved": k.incentive_reserved,
        "incentive_refunded": k.incentive_refunded,
        "incentive_payout_count": k.incentive_payout_count,
        "incentive_cancelled_count": k.incentive_cancelled_count,
        "reposition_accepted_count": k.reposition_accepted_count,
        "reposition_rejected_count": k.reposition_rejected_count,
        "reposition_productive_count": k.reposition_productive_count,
        "reposition_wasted_count": k.reposition_wasted_count,
        "reposition_accept_rate": k.reposition_accept_rate,
        "wasted_reposition_rate": k.wasted_reposition_rate,
        "driver_net_revenue_mean": k.driver_net_revenue_mean,
        "driver_net_revenue_std": k.driver_net_revenue_std,
        "remaining_budget": res.remaining_budget,
        "replay_path": str(res.replay_path) if res.replay_path else "",
        "replay_sha256": res.replay_sha256 or "",
    }


def _compute_paired_comparisons(
    by_policy: dict[PolicyName, list[DispatchKPIs]],
) -> dict[str, Any]:
    pairs: list[tuple[str, PolicyName, PolicyName]] = [
        ("B_minus_A", "B_reposition_zero_bonus", "A_baseline"),
        ("C_minus_A", "C_dynamic_incentive", "A_baseline"),
        ("C_minus_B", "C_dynamic_incentive", "B_reposition_zero_bonus"),
        ("D_minus_A", "D_rl_value_dispatch", "A_baseline"),
        ("D_minus_B", "D_rl_value_dispatch", "B_reposition_zero_bonus"),
        ("D_minus_C", "D_rl_value_dispatch", "C_dynamic_incentive"),
    ]
    out: dict[str, Any] = {}
    for label, treat, ctrl in pairs:
        if treat not in by_policy or ctrl not in by_policy:
            continue
        t_list = by_policy[treat]
        c_list = by_policy[ctrl]
        metrics: list[PairedComparisonResult] = [
            paired_difference_ci(
                [k.mean_dispatch_time_s for k in t_list],
                [k.mean_dispatch_time_s for k in c_list],
                metric_name="mean_dispatch_time_s",
            ),
            paired_difference_ci(
                [k.mean_wait_s for k in t_list],
                [k.mean_wait_s for k in c_list],
                metric_name="mean_wait_s",
            ),
            paired_difference_ci(
                [k.p95_wait_s for k in t_list],
                [k.p95_wait_s for k in c_list],
                metric_name="p95_wait_s",
            ),
            paired_difference_ci(
                [k.p99_wait_s for k in t_list],
                [k.p99_wait_s for k in c_list],
                metric_name="p99_wait_s",
            ),
            paired_difference_ci(
                [k.mean_pickup_distance_m for k in t_list],
                [k.mean_pickup_distance_m for k in c_list],
                metric_name="mean_pickup_distance_m",
            ),
            paired_difference_ci(
                [k.reposition_empty_distance_m for k in t_list],
                [k.reposition_empty_distance_m for k in c_list],
                metric_name="reposition_empty_distance_m",
            ),
            paired_difference_ci(
                [k.deadhead_ratio for k in t_list],
                [k.deadhead_ratio for k in c_list],
                metric_name="deadhead_ratio",
            ),
            paired_difference_ci(
                [k.unserved_rate for k in t_list],
                [k.unserved_rate for k in c_list],
                metric_name="unserved_rate",
            ),
            paired_difference_ci(
                [float(k.completed_calls) for k in t_list],
                [float(k.completed_calls) for k in c_list],
                metric_name="completed_calls",
            ),
            paired_difference_ci(
                [k.empty_distance_m for k in t_list],
                [k.empty_distance_m for k in c_list],
                metric_name="empty_distance_m",
            ),
            paired_difference_ci(
                [k.incentive_cost for k in t_list],
                [k.incentive_cost for k in c_list],
                metric_name="incentive_cost",
            ),
            paired_difference_ci(
                [k.driver_net_revenue_mean for k in t_list],
                [k.driver_net_revenue_mean for k in c_list],
                metric_name="driver_net_revenue_mean",
            ),
            paired_difference_ci(
                [k.mean_pressure for k in t_list],
                [k.mean_pressure for k in c_list],
                metric_name="mean_pressure",
            ),
            paired_difference_ci(
                [k.zone_shortage_std for k in t_list],
                [k.zone_shortage_std for k in c_list],
                metric_name="zone_shortage_std",
            ),
            paired_difference_ci(
                [k.reposition_accept_rate for k in t_list],
                [k.reposition_accept_rate for k in c_list],
                metric_name="reposition_accept_rate",
            ),
            paired_difference_ci(
                [k.wasted_reposition_rate for k in t_list],
                [k.wasted_reposition_rate for k in c_list],
                metric_name="wasted_reposition_rate",
            ),
        ]
        out[label] = [dataclasses.asdict(m) for m in metrics]
        out[f"{label}_roi"] = compute_cost_per_incremental_completed_ride(t_list, c_list)
    return out


def _aggregate_policy_group(kpis: Sequence[DispatchKPIs]) -> dict[str, Any]:
    def _mean(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    def _std(vals: list[float]) -> float | None:
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None)

    disp_times = [k.mean_dispatch_time_s for k in kpis if k.mean_dispatch_time_s is not None]
    p95_disp = [k.p95_dispatch_time_s for k in kpis if k.p95_dispatch_time_s is not None]
    waits = [k.mean_wait_s for k in kpis if k.mean_wait_s is not None]
    p95s = [k.p95_wait_s for k in kpis if k.p95_wait_s is not None]
    p99s = [k.p99_wait_s for k in kpis if k.p99_wait_s is not None]
    pickup_d = [k.mean_pickup_distance_m for k in kpis if k.mean_pickup_distance_m is not None]
    p95_pickup_d = [k.p95_pickup_distance_m for k in kpis if k.p95_pickup_distance_m is not None]
    unserved = [k.unserved_rate for k in kpis if k.unserved_rate is not None]
    completed = [float(k.completed_calls) for k in kpis]
    abandoned = [float(k.abandoned_count) for k in kpis]
    repo_empty_d = [k.reposition_empty_distance_m for k in kpis]
    empty_d = [k.empty_distance_m for k in kpis]
    deadhead = [k.deadhead_ratio for k in kpis if k.deadhead_ratio is not None]
    busy = [k.utilization for k in kpis]
    demand_z = [k.mean_demand_per_zone for k in kpis]
    supply_z = [k.mean_supply_per_zone for k in kpis]
    pressure_z = [k.mean_pressure for k in kpis]
    shortage_std = [k.zone_shortage_std for k in kpis]
    cost = [k.incentive_cost for k in kpis]
    reserved = [k.incentive_reserved for k in kpis]
    refunded = [k.incentive_refunded for k in kpis]
    repo_acc = [k.reposition_accept_rate for k in kpis if k.reposition_accept_rate is not None]
    repo_wasted = [k.wasted_reposition_rate for k in kpis if k.wasted_reposition_rate is not None]
    rev = [k.driver_net_revenue_mean for k in kpis]
    rev_std = [k.driver_net_revenue_std for k in kpis]

    return {
        "n_seeds": len(kpis),
        "mean_dispatch_time_s_mean": _mean(disp_times),
        "p95_dispatch_time_s_mean": _mean(p95_disp),
        "mean_wait_s_mean": _mean(waits),
        "mean_wait_s_std": _std(waits),
        "p95_wait_s_mean": _mean(p95s),
        "p99_wait_s_mean": _mean(p99s),
        "mean_pickup_distance_m_mean": _mean(pickup_d),
        "p95_pickup_distance_m_mean": _mean(p95_pickup_d),
        "reposition_empty_distance_m_mean": _mean(repo_empty_d),
        "empty_distance_m_mean": _mean(empty_d),
        "deadhead_ratio_mean": _mean(deadhead),
        "unserved_rate_mean": _mean(unserved),
        "unserved_rate_std": _std(unserved),
        "completed_count_mean": _mean(completed),
        "completed_calls_mean": _mean(completed),
        "abandoned_count_mean": _mean(abandoned),
        "utilization_mean": _mean(busy),
        "busy_utilization_mean": _mean(busy),
        "mean_demand_per_zone_mean": _mean(demand_z),
        "mean_supply_per_zone_mean": _mean(supply_z),
        "mean_pressure_mean": _mean(pressure_z),
        "zone_shortage_std_mean": _mean(shortage_std),
        "total_incentive_cost_mean": _mean(cost),
        "incentive_cost_mean": _mean(cost),
        "incentive_reserved_mean": _mean(reserved),
        "incentive_refunded_mean": _mean(refunded),
        "reposition_accept_rate_mean": _mean(repo_acc),
        "wasted_reposition_rate_mean": _mean(repo_wasted),
        "driver_net_revenue_mean": _mean(rev),
        "driver_net_revenue_std_mean": _mean(rev_std),
    }


class _CachedForecastProvider(ForecastProvider):
    """Shares exogenous ForecastBatches across policies A/B/C/D for the same (scenario, seed)."""

    def __init__(
        self,
        inner: RealModelGuardProvider,
        cached_by_iso: dict[str, ForecastBatch],
    ) -> None:
        self.inner = inner
        self.cached_by_iso = cached_by_iso
        self.total_requests = 0

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Any | None = None,
    ) -> ForecastBatch:
        self.total_requests += 1
        key = as_of.isoformat()
        if key in self.cached_by_iso:
            return self.cached_by_iso[key]
        batch = self.inner.predict(as_of, history, known_external=known_external)
        self.cached_by_iso[key] = batch
        return batch


_EXP_WORKER_STATE: dict[str, Any] = {}


def _init_exp_worker(
    checkpoint_dir: str,
    city_config_path: str,
    dispatch_config_path: str,
    nyc_data_dir: str | None,
    nyc_demand_scale: float,
    rl_checkpoint_dir: str | None,
    device: str,
) -> None:
    torch.set_num_threads(1)
    city_cfg: CityConfig = load_city_config(city_config_path)
    city_hash = compute_city_config_hash(city_cfg)
    disp_cfg: DispatchConfig = load_dispatch_config(dispatch_config_path)
    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device=device)
    demand_scale = float(nyc_demand_scale) if nyc_data_dir is not None else 1.0
    provider = RealModelGuardProvider(raw_provider, demand_scale=demand_scale)
    nyc_ctx = (
        _NYCRealTestContext(Path(nyc_data_dir), city_config_path)
        if nyc_data_dir is not None
        else None
    )
    rl_net: ZoneValueNetwork | None = None
    if rl_checkpoint_dir is not None:
        rl_net, _ = load_value_checkpoint(
            rl_checkpoint_dir,
            expected_city_config_hash=city_hash,
            device="cpu",
        )
    _EXP_WORKER_STATE.clear()
    _EXP_WORKER_STATE.update(
        {
            "city_cfg": city_cfg,
            "disp_cfg": disp_cfg,
            "provider": provider,
            "demand_scale": demand_scale,
            "nyc_ctx": nyc_ctx,
            "rl_net": rl_net,
            "forecast_cache": {},
        }
    )


def _run_exp_task(
    task: dict[str, Any],
) -> dict[str, Any]:
    state = _EXP_WORKER_STATE
    city_cfg: CityConfig = state["city_cfg"]
    disp_cfg: DispatchConfig = state["disp_cfg"]
    provider: RealModelGuardProvider = state["provider"]
    demand_scale: float = state["demand_scale"]
    nyc_ctx: _NYCRealTestContext | None = state["nyc_ctx"]
    rl_net: ZoneValueNetwork | None = state["rl_net"]

    sweep_group: str = task["sweep_group"]
    scen_name: ScenarioName = task["scen_name"]
    sens: SensitivityLevel = task["sens"]
    n_taxis: int = int(task["n_taxis"])
    seed: int = int(task["seed"])
    sim_duration: int = int(task["sim_duration"])
    duration_override: int | None = task["duration_override"]
    run_id_prefix: str = task["run_id_prefix"]
    policies: tuple[PolicyName, ...] = tuple(task["policies"])
    replay_dir_str: str | None = task["replay_dir"]
    export_replay: bool = bool(task["export_replay"])

    run_cfg = (
        disp_cfg
        if sens == disp_cfg.driver_response.sensitivity
        else disp_cfg.model_copy(
            update={
                "driver_response": disp_cfg.driver_response.model_copy(
                    update={"sensitivity": sens}
                )
            }
        )
    )

    if nyc_ctx is not None:
        spec, calls, hist_builder = nyc_ctx.select_window_and_calls(
            scen_name,
            seed=seed,
            duration_s=sim_duration,
            demand_scale=demand_scale,
            num_taxis=n_taxis,
            state=provider.state,
        )
        cache_key = (scen_name, seed, sim_duration)
        cached_map = state["forecast_cache"].setdefault(cache_key, {})
        wrapped_provider: ForecastProvider = _CachedForecastProvider(provider, cached_map)
    else:
        spec = default_scenario_spec(scen_name, num_taxis=n_taxis)
        if duration_override is not None:
            spec = override_scenario_duration(spec, duration_override)
        calls = generate_scenario_calls(city_cfg, spec, master_seed=seed)
        hist_builder = make_closed_loop_history_builder(spec, provider.state)
        wrapped_provider = provider

    calls_before = provider.call_count
    rows: list[dict[str, Any]] = []
    kpis_by_pol: dict[PolicyName, DispatchKPIs] = {}
    replays: dict[str, dict[str, str]] = {}

    for pol in policies:
        if sweep_group == "base":
            rid = f"{run_id_prefix}_{scen_name}_{sens}_t{n_taxis}_{pol[0]}_s{seed}"[:64]
        elif sweep_group == "driver_sensitivity":
            rid = f"{run_id_prefix}_drv_{scen_name}_{sens}_t{n_taxis}_{pol[0]}_s{seed}"[:64]
        else:
            rid = f"{run_id_prefix}_sup_{scen_name}_{sens}_t{n_taxis}_{pol[0]}_s{seed}"[:64]

        rep_path: Path | None = None
        if export_replay and replay_dir_str is not None:
            rep_path = Path(replay_dir_str) / f"{scen_name}_{pol}_s{seed}.jsonl"

        res = run_closed_loop(
            city_config=city_cfg,
            scenario=spec,
            policy_name=pol,
            master_seed=seed,
            run_id=rid,
            dispatch_config=run_cfg,
            forecast_provider=wrapped_provider,
            calls=calls,
            replay_output_path=rep_path,
            history_builder=hist_builder,
            value_network=rl_net if pol == "D_rl_value_dispatch" else None,
        )
        kpis_by_pol[pol] = res.kpis
        rows.append(
            _kpi_to_row(
                res,
                sweep_group=sweep_group,
                sensitivity=sens,
                num_taxis=n_taxis,
            )
        )
        if res.replay_path is not None and res.replay_sha256 is not None:
            replays[f"{scen_name}_{pol}_s{seed}"] = {
                "run_id": rid,
                "path": str(res.replay_path),
                "sha256": res.replay_sha256,
            }

    return {
        "sweep_group": sweep_group,
        "scen_name": scen_name,
        "sens": sens,
        "n_taxis": n_taxis,
        "seed": seed,
        "rows": rows,
        "kpis_by_pol": kpis_by_pol,
        "replays": replays,
        "provider_calls_delta": provider.call_count - calls_before,
    }


def run_experiment_suite(
    *,
    checkpoint_dir: Path | str,
    city_config_path: Path | str = "configs/city.yaml",
    dispatch_config_path: Path | str = "configs/dispatch.yaml",
    output_dir: Path | str = "outputs/nyc_real/experiments",
    run_id: str = "nyc_experiments",
    device: str = "cpu",
    scenarios: Sequence[ScenarioName] | None = None,
    seeds: Sequence[int] | None = None,
    duration_s: int | None = None,
    run_driver_sensitivity: bool = True,
    run_supply_sensitivity: bool = True,
    sensitivity_scenarios: Sequence[ScenarioName] = ("concentrated_demand", "rain"),
    replay_scenarios: Sequence[ScenarioName] = ("normal", "concentrated_demand", "rain"),
    replay_seed: int | None = None,
    nyc_data_dir: Path | str | None = None,
    nyc_demand_scale: float = 0.08,
    default_taxis: int | None = None,
    fleet_sizes_override: Sequence[int] | None = None,
    rl_checkpoint_dir: Path | str | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Execute closed-loop A/B/C (or A/B/C/D with --rl-checkpoint-dir) experiments."""
    city_cfg: CityConfig = load_city_config(city_config_path)
    city_hash = compute_city_config_hash(city_cfg)
    disp_cfg: DispatchConfig = load_dispatch_config(dispatch_config_path)

    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device="cpu")
    demand_scale = float(nyc_demand_scale) if nyc_data_dir is not None else 1.0
    model_version = raw_provider.model_version
    data_version = raw_provider.data_version

    if rl_checkpoint_dir is not None:
        _, rl_meta = load_value_checkpoint(
            rl_checkpoint_dir,
            expected_city_config_hash=city_hash,
            device="cpu",
        )
        active_policies: tuple[PolicyName, ...] = ALL_POLICIES_WITH_RL
    else:
        rl_meta = None
        active_policies = ALL_POLICIES

    nyc_meta: dict[str, Any] | None = (
        read_json(Path(nyc_data_dir) / "metadata.json") if nyc_data_dir is not None else None
    )
    base_taxis = int(default_taxis if default_taxis is not None else (5 if nyc_meta else 3))

    scen_list: list[ScenarioName] = list(scenarios or disp_cfg.experiment.scenarios)  # type: ignore[arg-type]
    seed_list: list[int] = list(seeds or disp_cfg.experiment.default_seeds)
    rep_seed = replay_seed if replay_seed is not None else seed_list[0]
    sim_duration = int(duration_s if duration_s is not None else disp_cfg.experiment.duration_s)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    replays_dir = out_root / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    default_sens: SensitivityLevel = disp_cfg.driver_response.sensitivity
    tasks: list[dict[str, Any]] = []

    # 1. Base scenarios x N seeds
    for scen_name in scen_list:
        for seed in seed_list:
            tasks.append(
                {
                    "sweep_group": "base",
                    "scen_name": scen_name,
                    "sens": default_sens,
                    "n_taxis": base_taxis,
                    "seed": seed,
                    "sim_duration": sim_duration,
                    "duration_override": duration_s,
                    "run_id_prefix": run_id,
                    "policies": active_policies,
                    "replay_dir": str(replays_dir),
                    "export_replay": (scen_name in replay_scenarios and seed == rep_seed),
                }
            )

    # 2. Driver-response sensitivity sweep
    sens_levels: list[SensitivityLevel] = list(
        disp_cfg.experiment.sensitivity_sweeps.driver_sensitivity  # type: ignore[arg-type]
    )
    if run_driver_sensitivity:
        for scen_name in sensitivity_scenarios:
            if scen_name not in scen_list:
                continue
            for sens in sens_levels:
                for seed in seed_list:
                    tasks.append(
                        {
                            "sweep_group": "driver_sensitivity",
                            "scen_name": scen_name,
                            "sens": sens,
                            "n_taxis": base_taxis,
                            "seed": seed,
                            "sim_duration": sim_duration,
                            "duration_override": duration_s,
                            "run_id_prefix": run_id,
                            "policies": active_policies,
                            "replay_dir": None,
                            "export_replay": False,
                        }
                    )

    # 3. Supply sensitivity sweep
    default_fleet = (
        [3, 5, 10]
        if nyc_meta is not None
        else disp_cfg.experiment.sensitivity_sweeps.taxi_fleet_sizes
    )
    fleet_sizes = list(
        fleet_sizes_override if fleet_sizes_override is not None else default_fleet
    )
    if run_supply_sensitivity:
        for scen_name in sensitivity_scenarios:
            if scen_name not in scen_list:
                continue
            for n_taxis in fleet_sizes:
                for seed in seed_list:
                    tasks.append(
                        {
                            "sweep_group": "supply_sensitivity",
                            "scen_name": scen_name,
                            "sens": default_sens,
                            "n_taxis": n_taxis,
                            "seed": seed,
                            "sim_duration": sim_duration,
                            "duration_override": duration_s,
                            "run_id_prefix": run_id,
                            "policies": active_policies,
                            "replay_dir": None,
                            "export_replay": False,
                        }
                    )

    if workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_ctx,
            initializer=_init_exp_worker,
            initargs=(
                str(checkpoint_dir),
                str(city_config_path),
                str(dispatch_config_path),
                str(nyc_data_dir) if nyc_data_dir is not None else None,
                demand_scale,
                str(rl_checkpoint_dir) if rl_checkpoint_dir is not None else None,
                "cpu",
            ),
        ) as pool:
            task_results = list(pool.map(_run_exp_task, tasks))
    else:
        _init_exp_worker(
            str(checkpoint_dir),
            str(city_config_path),
            str(dispatch_config_path),
            str(nyc_data_dir) if nyc_data_dir is not None else None,
            demand_scale,
            str(rl_checkpoint_dir) if rl_checkpoint_dir is not None else None,
            device,
        )
        task_results = [_run_exp_task(t) for t in tasks]

    all_rows: list[dict[str, Any]] = []
    exported_replays: dict[str, dict[str, str]] = {}
    total_provider_calls = 0

    base_kpis: dict[str, dict[PolicyName, list[DispatchKPIs]]] = {
        s: {p: [] for p in active_policies} for s in scen_list
    }
    drv_kpis: dict[str, dict[str, dict[PolicyName, list[DispatchKPIs]]]] = {}
    sup_kpis: dict[str, dict[str, dict[PolicyName, list[DispatchKPIs]]]] = {}

    for tr in task_results:
        all_rows.extend(tr["rows"])
        exported_replays.update(tr["replays"])
        total_provider_calls += int(tr["provider_calls_delta"])
        sg = tr["sweep_group"]
        sn = tr["scen_name"]
        if sg == "base":
            for pol, kpi in tr["kpis_by_pol"].items():
                base_kpis[sn][pol].append(kpi)
        elif sg == "driver_sensitivity":
            sens_key = str(tr["sens"])
            bucket = drv_kpis.setdefault(sn, {}).setdefault(
                sens_key, {p: [] for p in active_policies}
            )
            for pol, kpi in tr["kpis_by_pol"].items():
                bucket[pol].append(kpi)
        else:
            taxi_key = str(tr["n_taxis"])
            bucket = sup_kpis.setdefault(sn, {}).setdefault(
                taxi_key, {p: [] for p in active_policies}
            )
            for pol, kpi in tr["kpis_by_pol"].items():
                bucket[pol].append(kpi)

    if total_provider_calls <= 0:
        raise SchemaValidationError("ForecastProvider was never invoked during experiment suite")

    base_summary: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}
    for scen_name in scen_list:
        by_pol = base_kpis[scen_name]
        base_summary[scen_name] = {
            pol: _aggregate_policy_group(by_pol[pol]) for pol in active_policies
        }
        paired_comparisons[f"{scen_name}:{default_sens}:t{base_taxis}"] = (
            _compute_paired_comparisons(by_pol)
        )

    driver_sens_summary: dict[str, Any] = {}
    for scen_key, by_sens in drv_kpis.items():
        driver_sens_summary[scen_key] = {}
        for sens_key, by_pol in by_sens.items():
            driver_sens_summary[scen_key][sens_key] = {
                "policies": {pol: _aggregate_policy_group(by_pol[pol]) for pol in active_policies},
                "paired": _compute_paired_comparisons(by_pol),
            }

    supply_sens_summary: dict[str, Any] = {}
    for scen_key, by_taxis in sup_kpis.items():
        supply_sens_summary[scen_key] = {}
        for taxi_key, by_pol in by_taxis.items():
            supply_sens_summary[scen_key][taxi_key] = {
                "policies": {pol: _aggregate_policy_group(by_pol[pol]) for pol in active_policies},
                "paired": _compute_paired_comparisons(by_pol),
            }

    runs_csv = out_root / "per_run_metrics.csv"
    if all_rows:
        with runs_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    summary_payload: dict[str, Any] = {
        "run_id": run_id,
        "checkpoint_dir": str(checkpoint_dir),
        "rl_checkpoint_dir": str(rl_checkpoint_dir) if rl_checkpoint_dir is not None else None,
        "rl_model_version": rl_meta.get("model_version") if rl_meta is not None else None,
        "policies": list(active_policies),
        "model_version": model_version,
        "data_version": data_version,
        "data_source": str(nyc_meta.get("source", "nyc_tlc_yellow_2025"))
        if nyc_meta is not None
        else "synthetic",
        "nyc_data_dir": str(nyc_data_dir) if nyc_data_dir is not None else None,
        "nyc_demand_scale": demand_scale,
        "base_taxis": base_taxis,
        "workers": workers,
        "city_config_hash": city_hash,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "forecast_provider_calls": total_provider_calls,
        "is_test_fixture": False,
        "scenarios": scen_list,
        "seeds": seed_list,
        "base_summary": base_summary,
        "paired_comparisons": paired_comparisons,
        "driver_sensitivity": driver_sens_summary,
        "supply_sensitivity": supply_sens_summary,
        "exported_replays": exported_replays,
    }
    summary_json = write_json(out_root / "experiment_summary.json", summary_payload)
    paired_json = write_json(out_root / "paired_comparisons.json", paired_comparisons)

    artifacts = {
        "per_run_metrics": str(runs_csv),
        "experiment_summary": str(summary_json),
        "paired_comparisons": str(paired_json),
    }
    artifact_hashes = {
        "per_run_metrics": sha256_file(runs_csv),
        "experiment_summary": sha256_file(summary_json),
        "paired_comparisons": sha256_file(paired_json),
    }
    for rep_key, rep_info in exported_replays.items():
        artifacts[f"replay:{rep_key}"] = rep_info["path"]
        artifact_hashes[f"replay:{rep_key}"] = rep_info["sha256"]

    manifest = RunManifest(
        run_id=run_id,
        stage="g4_experiments",
        status=RunStatus.SUCCEEDED,
        city_config_hash=city_hash,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha=_git_sha(),
        master_seed=seed_list[0],
        policy_name="A_B_C_D_comparison" if rl_checkpoint_dir is not None else "A_B_C_comparison",
        data_version=data_version,
        model_version=model_version,
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": device,
            "workers": str(workers),
        },
        artifacts=artifacts,
        artifact_hashes=artifact_hashes,
    )
    write_run_manifest(out_root, manifest)
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run closed-loop A/B/C/D experiments with trained checkpoint."
    )
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--rl-checkpoint-dir", default=None)
    parser.add_argument("--city-config", default="configs/city.yaml")
    parser.add_argument("--dispatch-config", default="configs/dispatch.yaml")
    parser.add_argument("--output-dir", default="outputs/nyc_real/experiments")
    parser.add_argument("--run-id", default="nyc_experiments")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--duration-s", type=int, default=None)
    parser.add_argument("--skip-driver-sensitivity", action="store_true")
    parser.add_argument("--skip-supply-sensitivity", action="store_true")
    parser.add_argument(
        "--replay-scenarios",
        nargs="+",
        default=["normal", "concentrated_demand", "rain"],
    )
    parser.add_argument("--replay-seed", type=int, default=None)
    parser.add_argument("--nyc-data-dir", default=None)
    parser.add_argument("--nyc-demand-scale", type=float, default=0.08)
    parser.add_argument("--default-taxis", type=int, default=None)
    parser.add_argument("--fleet-sizes", nargs="+", type=int, default=None)
    args = parser.parse_args(argv)

    summary = run_experiment_suite(
        checkpoint_dir=args.checkpoint_dir,
        rl_checkpoint_dir=args.rl_checkpoint_dir,
        city_config_path=args.city_config,
        dispatch_config_path=args.dispatch_config,
        output_dir=args.output_dir,
        run_id=args.run_id,
        device=args.device,
        workers=args.workers,
        scenarios=args.scenarios,
        seeds=args.seeds,
        duration_s=args.duration_s,
        run_driver_sensitivity=not args.skip_driver_sensitivity,
        run_supply_sensitivity=not args.skip_supply_sensitivity,
        replay_scenarios=args.replay_scenarios,
        replay_seed=args.replay_seed,
        nyc_data_dir=args.nyc_data_dir,
        nyc_demand_scale=args.nyc_demand_scale,
        default_taxis=args.default_taxis,
        fleet_sizes_override=args.fleet_sizes,
    )
    print(
        f"Closed-loop experiments succeeded: run_id={summary['run_id']}, "
        f"policies={summary['policies']}, "
        f"model={summary['model_version']}, "
        f"source={summary['data_source']}, "
        f"provider_calls={summary['forecast_provider_calls']}, "
        f"replays={len(summary['exported_replays'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
