"""Train Policy D Spatiotemporal ZoneValueNetwork via SMDP Semi-Gradient TD(0).

Collects closed-loop vehicle transition tuples (s_origin, reward, s_dest, dt_s, done)
using real GRU forecasts (CheckpointForecastProvider) on STRICTLY DISJOINT training
seeds (default 1..96) and pre-test-split NYC TLC windows (never touching test split
or evaluation seeds 101..110).
"""

from __future__ import annotations

import argparse
import copy
import multiprocessing
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypeGuard
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

from common.errors import RunStatus, SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.ids_time import parse_kst_timestamp
from common.protocols import CallRecord, ForecastBatch, ForecastProvider
from common.rng import KeyedRandomContext
from common.spatial import CityConfig, compute_city_config_hash, load_city_config
from common.storage import read_json, read_parquet, sha256_file, write_json
from module1_simulation.engine.vehicles import ObstacleSpec
from module1_simulation.engine.world import TrafficWorld
from module2_preprocessing.pipeline import PreprocessingState, build_inference_tensor
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.policies import DispatchConfig, load_dispatch_config
from module4_dispatch.rl_value import (
    RL_NUM_ZONE_FEATURES,
    RL_ZONE_FEATURE_NAMES,
    ReplayBuffer,
    SMDPTransition,
    ZoneValueNetwork,
    collect_smdp_transitions,
    load_value_checkpoint,
    save_value_checkpoint,
    smdp_td_update_epoch,
)
from module4_dispatch.runner import (
    ScenarioName,
    ScenarioSpec,
    default_scenario_spec,
    generate_scenario_calls,
    override_scenario_duration,
)
from scripts.pipeline_contract import RunManifest, write_run_manifest
from scripts.run_experiments import RealModelGuardProvider, make_closed_loop_history_builder

DEFAULT_TRAIN_SEED_START: int = 1
DEFAULT_TRAIN_SEED_END: int = 96
DEFAULT_TRAIN_SEEDS: tuple[int, ...] = tuple(
    range(DEFAULT_TRAIN_SEED_START, DEFAULT_TRAIN_SEED_END + 1)
)
DEFAULT_EVAL_SEEDS_FORBIDDEN: tuple[int, ...] = tuple(range(101, 111))
DEFAULT_MAX_REPLAY_SIZE: int = 250_000
UTC = timezone.utc
D_POLICY_NAME = "D_rl_value_dispatch"
D_V2_MODEL_VERSION = "rl_value_smdp_v2"
NYC_SCENARIO_SLOTS: dict[ScenarioName, tuple[int, int]] = {
    "normal": (13, 30),
    "concentrated_demand": (18, 0),
    "rain": (18, 0),
    "announced_event": (8, 30),
    "unannounced_event": (23, 0),
    "obstacle": (17, 30),
}


@dataclass(frozen=True, slots=True)
class _TrainInterval:
    start: datetime
    end: datetime

    @classmethod
    def from_metadata(
        cls, start: str | datetime, end: str | datetime, metadata_path: Path
    ) -> _TrainInterval:
        lo = parse_kst_timestamp(start).astimezone(UTC)
        hi = parse_kst_timestamp(end).astimezone(UTC)
        if not lo < hi or lo.microsecond or hi.microsecond:
            raise SchemaValidationError(
                "Training interval requires train_start < train_end at whole seconds"
            )
        meta = read_json(metadata_path)
        if meta.get("is_synthetic") is not False or not meta.get("source"):
            raise SchemaValidationError(
                "Explicit training interval requires real NYC source metadata"
            )
        data_lo = parse_kst_timestamp(str(meta["start_time"])).astimezone(UTC)
        data_hi = parse_kst_timestamp(str(meta["end_time"])).astimezone(UTC)
        if not data_lo <= lo < hi <= data_hi:
            raise SchemaValidationError(
                f"Training interval [{lo}, {hi}) is outside NYC dataset [{data_lo}, {data_hi})"
            )
        view_name = meta.get("view_name")
        if view_name is not None and not str(view_name).startswith("train_"):
            raise SchemaValidationError(f"Cannot train on NYC view {view_name!r}")
        target_lo = parse_kst_timestamp(str(meta.get("target_start_time", data_lo)))
        target_hi = parse_kst_timestamp(str(meta.get("target_end_time", data_hi)))
        if not target_lo <= lo < hi <= target_hi:
            raise SchemaValidationError("Training interval is outside the NYC view's target bounds")
        return cls(lo, hi)

    def latest_start(self, duration_s: int) -> datetime:
        latest = self.end - timedelta(seconds=duration_s)
        if duration_s <= 0 or latest < self.start:
            raise SchemaValidationError(
                f"Episode duration {duration_s}s does not fit "
                f"training interval [{self.start}, {self.end})"
            )
        return latest


@dataclass(frozen=True, slots=True)
class _RolloutWindow:
    scenario: ScenarioName
    seed: int
    fleet_size: int
    start: str
    end: str
    call_count: int
    forecast_device: str
    value_device: str


@dataclass(frozen=True, slots=True)
class RolloutResult:
    vehicle_transitions: list[SMDPTransition]
    stats: dict[str, float]
    window: _RolloutWindow | None = None


class _CachedForecastProvider(ForecastProvider):
    """Serves precomputed ForecastBatches for exogenous history, avoiding duplicate GRU runs."""

    def __init__(
        self,
        inner: RealModelGuardProvider,
        cached_by_iso: dict[str, ForecastBatch],
    ) -> None:
        self.inner = inner
        self.cached_by_iso = cached_by_iso

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Any | None = None,
    ) -> ForecastBatch:
        key = as_of.isoformat()
        if key in self.cached_by_iso:
            return self.cached_by_iso[key]
        batch = self.inner.predict(as_of, history, known_external=known_external)
        self.cached_by_iso[key] = batch
        return batch


class _NYCTrainWindowContext:
    """Selects pre-test-split NYC TLC windows strictly disjoint from evaluation test split."""

    def __init__(
        self,
        nyc_data_dir: Path,
        city_config_path: Path | str,
        train_interval: _TrainInterval | None = None,
    ) -> None:
        self.data_dir = nyc_data_dir
        self.city_config_path = city_config_path
        self.train_interval = train_interval
        self._explicit_starts: dict[tuple[ScenarioName, int], tuple[datetime, ...]] = {}
        self.meta = read_json(nyc_data_dir / "metadata.json")
        self.tz = ZoneInfo(str(self.meta.get("timezone", "America/New_York")))
        self.calls_df = read_parquet(nyc_data_dir / "calls.parquet")
        self.weather_df = read_parquet(nyc_data_dir / "weather.parquet")
        self.events_df = read_parquet(nyc_data_dir / "events.parquet")
        self.traffic_df = read_parquet(nyc_data_dir / "traffic.parquet")
        bin_obs_path = nyc_data_dir / "bin_observations.parquet"
        self.bin_obs_df = read_parquet(bin_obs_path) if bin_obs_path.exists() else None
        if train_interval is not None:
            time_columns = (
                (self.calls_df, ("requested_at",)),
                (self.weather_df, ("valid_at", "available_at")),
                (self.events_df, ("event_start", "event_end", "available_at")),
                (self.traffic_df, ("timestamp", "available_at")),
                (self.bin_obs_df, ("bin_start",)),
            )
            for frame, columns in time_columns:
                if frame is not None:
                    for column in columns:
                        if column in frame:
                            frame[column] = pd.to_datetime(
                                frame[column], utc=True, format="ISO8601"
                            ).dt.as_unit("ns")
            if not self.events_df.empty:
                # Retain events active at the origin without exposing pre-origin features.
                self.events_df.loc[
                    self.events_df["event_start"] < train_interval.start, "event_start"
                ] = train_interval.start
                self.events_df.loc[
                    self.events_df["event_end"] > train_interval.end, "event_end"
                ] = train_interval.end

        self.call_epochs = (
            pd.to_datetime(self.calls_df["requested_at"], utc=True).dt.as_unit("ns").astype("int64")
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
        test_bins = (
            min(total_bins, max(12, 3 * 7 * 288))
            if total_bins >= 36_288
            else max(12, total_bins // 6)
        )
        self.test_start_dt = self.end_dt - timedelta(seconds=test_bins * step_s)
        self.train_earliest_dt = min(
            self.test_start_dt - timedelta(hours=2),
            self.start_dt + timedelta(days=8),
        )
        if self.train_earliest_dt < self.start_dt:
            self.train_earliest_dt = self.start_dt

        obs_w = self.weather_df.loc[self.weather_df["record_type"] == "observed"].copy()
        w_ts = pd.to_datetime(obs_w["valid_at"], utc=True)
        rain_lo = train_interval.start if train_interval else self.train_earliest_dt
        rain_hi = train_interval.end if train_interval else self.test_start_dt
        rain_w = obs_w.loc[(w_ts >= rain_lo) & (w_ts < rain_hi) & (obs_w["precip_mm"] > 0.0)]
        self.rain_timestamps = [parse_kst_timestamp(str(t)) for t in rain_w["valid_at"].tolist()]

    def _explicit_window_start(
        self, scenario: ScenarioName, seed: int, duration_s: int, interval: _TrainInterval
    ) -> datetime:
        key = (scenario, duration_s)
        if key not in self._explicit_starts:
            latest = interval.latest_start(duration_s)
            starts: list[datetime] = []
            if scenario == "rain":
                starts = sorted(
                    {
                        t.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
                        for t in self.rain_timestamps
                    }
                )
                starts = [t for t in starts if interval.start <= t <= latest]
            if not starts:
                hour, minute = NYC_SCENARIO_SLOTS[scenario]
                day = interval.start.astimezone(self.tz).date()
                last_day = latest.astimezone(self.tz).date()
                candidates: list[datetime] = []
                while day <= last_day:
                    slot = datetime(
                        day.year, day.month, day.day, hour, minute, tzinfo=self.tz
                    ).astimezone(UTC)
                    if interval.start <= slot <= latest:
                        candidates.append(slot)
                        preferred = (
                            day.weekday() in (4, 5)
                            if scenario == "unannounced_event"
                            else day.weekday() < 5
                        )
                        if preferred:
                            starts.append(slot)
                    day += timedelta(days=1)
                # Short intervals may not intersect any scenario slot; latest still fits.
                starts = starts or candidates or [latest]
            self._explicit_starts[key] = tuple(starts)
        options = self._explicit_starts[key]
        return options[int(np.random.default_rng(seed).integers(len(options)))]

    def _window_start(self, scenario: ScenarioName, seed: int, duration_s: int) -> datetime:
        if self.train_interval is not None:
            return self._explicit_window_start(scenario, seed, duration_s, self.train_interval)

        # Preserve the legacy calendar and pre-test cutoffs when no interval is supplied.
        if scenario == "rain" and self.rain_timestamps:
            chosen = self.rain_timestamps[seed % len(self.rain_timestamps)].astimezone(self.tz)
            win_start = chosen.replace(minute=0, second=0, microsecond=0)
        else:
            lo_local = self.train_earliest_dt.astimezone(self.tz)
            hi_local = self.test_start_dt.astimezone(self.tz)
            days: list[datetime] = []
            cur = datetime(lo_local.year, lo_local.month, lo_local.day, tzinfo=self.tz)
            while cur + timedelta(days=1) <= hi_local:
                if cur >= lo_local:
                    days.append(cur)
                cur += timedelta(days=1)
            days = days or [lo_local]
            if scenario == "unannounced_event":
                preferred = [d for d in days if d.weekday() in (4, 5)] or days
            else:
                preferred = [d for d in days if d.weekday() < 5] or days
            chosen = preferred[seed % len(preferred)]
            hour, minute = NYC_SCENARIO_SLOTS[scenario]
            win_start = chosen.replace(hour=hour, minute=minute)
        if win_start < self.start_dt:
            win_start = self.start_dt
        if win_start + timedelta(seconds=duration_s) > self.test_start_dt:
            win_start = max(self.start_dt, self.test_start_dt - timedelta(seconds=duration_s))
        return win_start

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
        win_start = self._window_start(scenario_name, seed, duration_s)
        rain_mm = 0.0
        speed_scale = 1.0
        obstacles: tuple[ObstacleSpec, ...] = ()
        if scenario_name == "rain":
            rain_mm = 8.0
            speed_scale = 0.82
        elif scenario_name == "obstacle":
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
        win_start_ep = int(win_start.timestamp())
        win_end_ep = win_start_ep + duration_s
        mask = (self.call_epochs >= win_start_ep) & (self.call_epochs < win_end_ep)
        sub_df = self.calls_df.loc[mask].copy()

        rng = KeyedRandomContext(
            master_seed=seed, namespace=f"nyc_train_thin_{scenario_name}"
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
                    requested_at=(
                        row["requested_at"].isoformat()
                        if self.train_interval is not None
                        else str(row["requested_at"])
                    ),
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

        hist_lo_ep = win_start_ep - 8 * 86400
        ext_lo_ep = win_start_ep - 9 * 86400
        ext_hi_ep = win_end_ep + 86400
        event_mask = (self.event_ends >= ext_lo_ep) & (self.event_starts < ext_hi_ep)
        if self.train_interval is not None:
            train_lo = int(self.train_interval.start.timestamp())
            train_hi = int(self.train_interval.end.timestamp())
            hist_lo_ep = max(hist_lo_ep, train_lo)
            ext_lo_ep = max(ext_lo_ep, train_lo)
            ext_hi_ep = min(ext_hi_ep, train_hi)
            event_mask = (self.event_ends > ext_lo_ep) & (self.event_starts < ext_hi_ep)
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
            self.events_df.loc[event_mask].copy() if len(self.event_starts) > 0 else self.events_df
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


_TRAIN_WORKER_STATE: dict[str, Any] = {}


def _init_train_worker(
    checkpoint_dir: str,
    city_config_path: str,
    dispatch_config_path: str,
    nyc_data_dir: str | None,
    nyc_demand_scale: float,
    device: str,
    train_interval: _TrainInterval | None = None,
    initial_dims: tuple[int, int] | None = None,
) -> None:
    torch.set_num_threads(1)
    city_cfg = load_city_config(city_config_path)
    disp_cfg = load_dispatch_config(dispatch_config_path)
    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device=device)
    demand_scale = float(nyc_demand_scale) if nyc_data_dir is not None else 1.0
    provider = RealModelGuardProvider(raw_provider, demand_scale=demand_scale)
    nyc_ctx = (
        _NYCTrainWindowContext(Path(nyc_data_dir), city_config_path, train_interval)
        if nyc_data_dir is not None
        else None
    )
    _TRAIN_WORKER_STATE.clear()
    _TRAIN_WORKER_STATE.update(
        {
            "city_cfg": city_cfg,
            "disp_cfg": disp_cfg,
            "provider": provider,
            "demand_scale": demand_scale,
            "nyc_ctx": nyc_ctx,
            "forecast_cache": {},
            "device": device,
            "initial_dims": initial_dims,
        }
    )


def _run_rollout_task(
    task: tuple[ScenarioName, int, int, int, float, dict[str, Any]],
) -> RolloutResult:
    scen_name, seed, num_taxis, duration_s, epsilon, state_dict = task
    state = _TRAIN_WORKER_STATE
    city_cfg: CityConfig = state["city_cfg"]
    disp_cfg: DispatchConfig = state["disp_cfg"]
    provider: RealModelGuardProvider = state["provider"]
    demand_scale: float = state["demand_scale"]
    nyc_ctx: _NYCTrainWindowContext | None = state["nyc_ctx"]

    device: str = state["device"]
    initial_dims: tuple[int, int] | None = state["initial_dims"]
    input_dim, hidden_dim = initial_dims or (RL_NUM_ZONE_FEATURES, 64)
    net = ZoneValueNetwork(input_dim=input_dim, hidden_dim=hidden_dim)
    net.load_state_dict(state_dict)
    net.to(device)
    net.eval()

    if nyc_ctx is not None:
        spec, calls, hist_builder = nyc_ctx.select_window_and_calls(
            scen_name,
            seed=seed,
            duration_s=duration_s,
            demand_scale=demand_scale,
            num_taxis=num_taxis,
            state=provider.state,
        )
        cache_key = (scen_name, seed, duration_s)
        cached_map = state["forecast_cache"].setdefault(cache_key, {})
        wrapped_provider: ForecastProvider = _CachedForecastProvider(provider, cached_map)
    else:
        spec = override_scenario_duration(
            default_scenario_spec(scen_name, num_taxis=num_taxis),
            duration_s,
        )
        calls = generate_scenario_calls(city_cfg, spec, master_seed=seed)
        hist_builder = make_closed_loop_history_builder(spec, provider.state)
        wrapped_provider = provider

    vehicle_transitions, stats = collect_smdp_transitions(
        city_config=city_cfg,
        scenario=spec,
        master_seed=seed,
        dispatch_config=disp_cfg,
        value_network=net,
        forecast_provider=wrapped_provider,
        calls=calls,
        history_builder=hist_builder,
        exploration_epsilon=epsilon,
    )
    window = None
    if nyc_ctx is not None and nyc_ctx.train_interval is not None:
        start = parse_kst_timestamp(spec.start_time).astimezone(UTC)
        window = _RolloutWindow(
            scenario=spec.name,
            seed=seed,
            fleet_size=spec.num_taxis,
            start=start.isoformat(),
            end=(start + timedelta(seconds=spec.duration_s)).isoformat(),
            call_count=len(calls),
            forecast_device=str(next(provider.inner.model.parameters()).device),
            value_device=str(next(net.parameters()).device),
        )
    return RolloutResult(vehicle_transitions, stats, window)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _build_balanced_rollout_schedule(
    scen_list: Sequence[ScenarioName],
    train_seed_list: Sequence[int],
    fleet_list: Sequence[int],
    np_rng: np.random.Generator,
) -> list[tuple[ScenarioName, int, int]]:
    """Build deterministic, scenario- and fleet-balanced (scenario, seed, fleet) schedule."""
    per_scen: dict[ScenarioName, list[tuple[ScenarioName, int, int]]] = {}
    for s_name in scen_list:
        by_fleet: dict[int, list[tuple[ScenarioName, int, int]]] = {}
        for n_taxis in fleet_list:
            seeds_copy = [int(s) for s in train_seed_list]
            np_rng.shuffle(seeds_copy)  # type: ignore[arg-type]
            by_fleet[n_taxis] = [(s_name, t_seed, n_taxis) for t_seed in seeds_copy]

        scen_items: list[tuple[ScenarioName, int, int]] = []
        for idx in range(len(train_seed_list)):
            fleet_order = list(fleet_list)
            np_rng.shuffle(fleet_order)  # type: ignore[arg-type]
            for n_taxis in fleet_order:
                scen_items.append(by_fleet[n_taxis][idx])
        per_scen[s_name] = scen_items

    combos: list[tuple[ScenarioName, int, int]] = []
    n_per_scen = len(train_seed_list) * len(fleet_list)
    for idx in range(n_per_scen):
        scen_order = list(scen_list)
        np_rng.shuffle(scen_order)  # type: ignore[arg-type]
        for s_name in scen_order:
            combos.append(per_scen[s_name][idx])
    return combos


def _is_scenario_name(name: str) -> TypeGuard[ScenarioName]:
    return name in NYC_SCENARIO_SLOTS


def _validated_scenarios(names: Sequence[str]) -> list[ScenarioName]:
    result: list[ScenarioName] = []
    for name in names:
        if not _is_scenario_name(name):
            raise SchemaValidationError(f"Unknown scenario_name: {name!r}")
        result.append(name)
    return result


def _dataset_provenance(data_dir: Path) -> dict[str, str | dict[str, str]]:
    """Hash the real NYC inputs, and check file hashes declared by the ingester."""
    paths = [
        "metadata.json",
        "calls.parquet",
        "weather.parquet",
        "events.parquet",
        "traffic.parquet",
    ]
    for optional in ("bin_observations.parquet", "run_manifest.json"):
        if (data_dir / optional).exists():
            paths.append(optional)
    meta = read_json(data_dir / "metadata.json")
    hashes = {name: sha256_file(data_dir / name) for name in paths}
    for name, digest in hashes.items():
        if name.endswith(".parquet"):
            declared = meta.get("file_hashes", {}).get(Path(name).stem)
            if declared is not None and declared != digest:
                raise SchemaValidationError(f"NYC dataset file hash mismatch: {data_dir / name}")
    return {
        "path": str(data_dir.resolve()),
        "source": str(meta["source"]),
        "view_name": str(meta.get("view_name", "")),
        "source_metadata_sha256": str(meta.get("source_provenance", {}).get("metadata_sha256", "")),
        "dataset_start": parse_kst_timestamp(str(meta["start_time"])).astimezone(UTC).isoformat(),
        "dataset_end": parse_kst_timestamp(str(meta["end_time"])).astimezone(UTC).isoformat(),
        "sha256": hashes,
    }


def train_rl_value_network(
    *,
    checkpoint_dir: Path | str,
    output_dir: Path | str,
    city_config_path: Path | str = "configs/city.yaml",
    dispatch_config_path: Path | str = "configs/dispatch.yaml",
    nyc_data_dir: Path | str | None = None,
    nyc_demand_scale: float = 0.08,
    scenarios: Sequence[ScenarioName] | None = None,
    train_seeds: Sequence[int] | None = None,
    train_seed_start: int = DEFAULT_TRAIN_SEED_START,
    train_seed_end: int = DEFAULT_TRAIN_SEED_END,
    forbidden_eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS_FORBIDDEN,
    fleet_sizes: Sequence[int] | None = None,
    duration_s: int | None = None,
    iterations: int = 10,
    episodes_per_iter: int = 96,
    epochs_per_iter: int = 15,
    max_replay_size: int = DEFAULT_MAX_REPLAY_SIZE,
    batch_size: int = 256,
    lr: float = 1e-3,
    gamma: float = 0.92,
    tau: float = 0.05,
    epsilon_start: float = 0.30,
    epsilon_end: float = 0.05,
    workers: int = 1,
    device: str = "cpu",
    seed: int = 2026,
    train_start: str | datetime | None = None,
    train_end: str | datetime | None = None,
    init_checkpoint_dir: Path | str | None = None,
    init_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Train ZoneValueNetwork with SMDP Semi-Gradient TD(0) and save checkpoint."""
    if train_seeds is not None:
        train_seed_list = [int(s) for s in train_seeds]
    else:
        if int(train_seed_start) > int(train_seed_end):
            raise SchemaValidationError(
                f"train_seed_start ({train_seed_start}) > train_seed_end ({train_seed_end})"
            )
        train_seed_list = list(range(int(train_seed_start), int(train_seed_end) + 1))

    forbidden_set = {int(s) for s in forbidden_eval_seeds}
    overlap = sorted(set(train_seed_list) & forbidden_set)
    if overlap:
        raise SchemaValidationError(f"Training seeds overlap forbidden evaluation seeds: {overlap}")
    if not train_seed_list:
        raise SchemaValidationError("train_seeds must be non-empty")
    if max_replay_size <= 0:
        raise SchemaValidationError(f"max_replay_size must be > 0, got {max_replay_size}")
    if init_checkpoint_sha256 is not None and init_checkpoint_dir is None:
        raise SchemaValidationError("--init-checkpoint-sha256 requires --init-checkpoint-dir")
    if init_checkpoint_dir is not None:
        if Path(init_checkpoint_dir).resolve() == Path(output_dir).resolve():
            raise SchemaValidationError("Training output cannot overwrite the D v2 initialization")

    if (train_start is None) != (train_end is None):
        raise SchemaValidationError("Provide both train_start and train_end")
    train_interval = None
    if train_start is not None and train_end is not None:
        if nyc_data_dir is None:
            raise SchemaValidationError("Explicit training interval requires --nyc-data-dir")
        if min(iterations, episodes_per_iter, epochs_per_iter, workers) <= 0:
            raise SchemaValidationError(
                "Explicit training requires positive iterations, episodes, epochs and workers"
            )
        train_interval = _TrainInterval.from_metadata(
            train_start, train_end, Path(nyc_data_dir) / "metadata.json"
        )

    city_cfg = load_city_config(city_config_path)
    city_hash = compute_city_config_hash(city_cfg)
    disp_cfg = load_dispatch_config(dispatch_config_path)
    sim_duration = int(duration_s if duration_s is not None else disp_cfg.experiment.duration_s)
    if train_interval is not None:
        train_interval.latest_start(sim_duration)
    scen_list = _validated_scenarios(scenarios or disp_cfg.experiment.scenarios)
    if fleet_sizes is not None:
        fleet_list = [int(n) for n in fleet_sizes]
    elif nyc_data_dir is not None:
        fleet_list = [3, 5, 10]
    else:
        fleet_list = [3, 5]

    torch_device = torch.device(device)
    extended_run = train_interval is not None or init_checkpoint_dir is not None
    if train_interval is not None and torch_device.type == "cuda" and not torch.cuda.is_available():
        raise SchemaValidationError("CUDA requested for explicit training but CUDA is unavailable")
    data_source = "nyc_tlc_yellow_2025" if nyc_data_dir is not None else "synthetic"
    dataset_provenance = None
    if nyc_data_dir is not None:
        data_dir = Path(nyc_data_dir)
        if train_interval is not None:
            dataset_provenance = _dataset_provenance(data_dir)
            data_source = str(dataset_provenance["source"])
            if not scen_list or not fleet_list or min(fleet_list) <= 0:
                raise SchemaValidationError(
                    "Explicit training requires scenarios and positive fleet sizes"
                )
    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device="cpu")
    model_version = raw_provider.model_version
    data_version = raw_provider.data_version
    del raw_provider

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    policy_version = D_V2_MODEL_VERSION
    initial_dims = None
    initialization = {"mode": "random"}
    if init_checkpoint_dir is None:
        online_net = ZoneValueNetwork(input_dim=RL_NUM_ZONE_FEATURES, hidden_dim=64).to(
            torch_device
        )
    else:
        init_dir = Path(init_checkpoint_dir).resolve()
        weights_sha = sha256_file(init_dir / "value_net.pt")
        if init_checkpoint_sha256 is not None and weights_sha != init_checkpoint_sha256:
            raise SchemaValidationError(f"D v2 initialization weights hash mismatch: {init_dir}")
        online_net, init_meta = load_value_checkpoint(
            init_dir, expected_city_config_hash=city_hash, device=device
        )
        if (
            init_meta.get("policy_name", D_POLICY_NAME) != D_POLICY_NAME
            or init_meta.get("model_version") != D_V2_MODEL_VERSION
            or init_meta.get("feature_names") != list(RL_ZONE_FEATURE_NAMES)
            or online_net.input_dim != len(RL_ZONE_FEATURE_NAMES)
        ):
            raise SchemaValidationError(
                f"Expected a compatible Policy D v2 initialization: {init_dir}"
            )
        initial_dims = (online_net.input_dim, online_net.hidden_dim)
        online_net.train()
        initialization = {
            "mode": "warm_start_weights_only",
            "checkpoint_dir": str(init_dir),
            "value_net_sha256": weights_sha,
            "value_meta_sha256": sha256_file(init_dir / "value_meta.json"),
            "model_version": D_V2_MODEL_VERSION,
        }
        policy_version = "rl_value_smdp_v2.1"
    actual_device = str(next(online_net.parameters()).device)
    target_net = copy.deepcopy(online_net).to(torch_device)
    target_net.eval()
    optimizer = torch.optim.AdamW(online_net.parameters(), lr=lr, weight_decay=1e-4)

    replay = ReplayBuffer(capacity=int(max_replay_size))
    history: list[dict[str, Any]] = []

    combos = _build_balanced_rollout_schedule(
        scen_list=scen_list,
        train_seed_list=train_seed_list,
        fleet_list=fleet_list,
        np_rng=np_rng,
    )

    rollout_windows: list[_RolloutWindow] = []
    worker_args = (
        str(checkpoint_dir),
        str(city_config_path),
        str(dispatch_config_path),
        str(nyc_data_dir) if nyc_data_dir is not None else None,
        float(nyc_demand_scale),
        device if extended_run else "cpu",
        train_interval,
        initial_dims,
    )
    pool: ProcessPoolExecutor | None = None
    if workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_ctx,
            initializer=_init_train_worker,
            initargs=worker_args,
        )
    else:
        _init_train_worker(*worker_args)

    combo_cursor = 0
    try:
        for it in range(iterations):
            frac = it / max(1, iterations - 1)
            eps = float(epsilon_start + frac * (epsilon_end - epsilon_start))
            cpu_weights = {k: v.detach().cpu() for k, v in online_net.state_dict().items()}

            tasks: list[tuple[ScenarioName, int, int, int, float, dict[str, Any]]] = []
            scen_counts: dict[str, int] = {str(s): 0 for s in scen_list}
            for _ in range(episodes_per_iter):
                s_name, t_seed, n_taxis = combos[combo_cursor % len(combos)]
                combo_cursor += 1
                scen_counts[str(s_name)] = scen_counts.get(str(s_name), 0) + 1
                tasks.append((s_name, t_seed, n_taxis, sim_duration, eps, cpu_weights))

            if pool is not None:
                results = list(pool.map(_run_rollout_task, tasks))
            else:
                results = [_run_rollout_task(t) for t in tasks]

            iter_transitions = 0
            iter_completed = 0.0
            for result in results:
                if train_interval is not None:
                    if result.window is None:
                        raise SchemaValidationError(
                            "Explicit rollout did not provide window evidence"
                        )
                    if (
                        result.window.forecast_device != actual_device
                        or result.window.value_device != actual_device
                    ):
                        raise SchemaValidationError(
                            f"Rollout model devices differ from learner device {actual_device}"
                        )
                    rollout_windows.append(result.window)
                replay.extend(result.vehicle_transitions)
                iter_transitions += len(result.vehicle_transitions)
                iter_completed += result.stats["completed_calls"]
            if extended_run and not iter_transitions:
                raise SchemaValidationError("Policy D collected no training transitions")

            epoch_losses: list[float] = []
            for _ in range(epochs_per_iter):
                loss_val = smdp_td_update_epoch(
                    online_net=online_net,
                    target_net=target_net,
                    optimizer=optimizer,
                    transitions=replay.items,
                    gamma=gamma,
                    tau=tau,
                    batch_size=batch_size,
                    rng=np_rng,
                    device=torch_device,
                )
                epoch_losses.append(loss_val)

            mean_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            final_loss = float(epoch_losses[-1]) if epoch_losses else 0.0
            history.append(
                {
                    "iteration": it + 1,
                    "epsilon": eps,
                    "collected_transitions": iter_transitions,
                    "replay_size": len(replay),
                    "mean_completed_calls": iter_completed / max(1, len(results)),
                    "mean_huber_loss": mean_loss,
                    "final_huber_loss": final_loss,
                    "scenario_counts": scen_counts,
                }
            )
            print(
                f"[RL-TD iter {it + 1}/{iterations}] eps={eps:.3f} "
                f"transitions={iter_transitions} replay={len(replay)} "
                f"mean_completed={iter_completed / max(1, len(results)):.2f} "
                f"loss={final_loss:.5f}"
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    out_root = Path(output_dir)
    total_transitions = sum(entry["collected_transitions"] for entry in history)
    window_path = None
    window_sha = None
    run_provenance: dict[str, Any] = {}
    if extended_run:
        forecast_dir = Path(checkpoint_dir)
        run_provenance = {
            "policy_name": D_POLICY_NAME,
            "total_collected_transitions": total_transitions,
            "initialization": initialization,
            "device_requested": device,
            "device_used": actual_device,
            "forecast_data_version": data_version,
            "forecast_checkpoint_sha256": sha256_file(forecast_dir / "checkpoint.pt"),
            "forecast_preprocessing_sha256": sha256_file(forecast_dir / "preprocessing_state.json"),
            "dispatch_config_sha256": sha256_file(dispatch_config_path),
            "trainer_sha256": sha256_file(Path(__file__)),
        }
    if train_interval is not None:
        window_path = write_json(
            out_root / "train_windows.json",
            {
                "train_start": train_interval.start.isoformat(),
                "train_end": train_interval.end.isoformat(),
                "episode_count": len(rollout_windows),
                "episodes": [asdict(window) for window in rollout_windows],
            },
        )
        window_sha = sha256_file(window_path)
        run_provenance.update(
            {
                "train_start": train_interval.start.isoformat(),
                "train_end": train_interval.end.isoformat(),
                "dataset_manifest": dataset_provenance,
                "train_windows_sha256": window_sha,
                "episodes_collected": len(rollout_windows),
            }
        )
    hyperparams = {
        "iterations": iterations,
        "episodes_per_iter": episodes_per_iter,
        "epochs_per_iter": epochs_per_iter,
        "max_replay_size": int(max_replay_size),
        "batch_size": batch_size,
        "lr": lr,
        "gamma": gamma,
        "tau": tau,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "duration_s": sim_duration,
        "fleet_sizes": fleet_list,
        "scenarios": scen_list,
        "nyc_demand_scale": float(nyc_demand_scale) if nyc_data_dir is not None else 1.0,
        "seed": seed,
    }
    net_path, meta_path = save_value_checkpoint(
        out_root,
        online_net,
        city_config_hash=city_hash,
        train_seeds=train_seed_list,
        hyperparams=hyperparams,
        training_loss_history=history,
        rl_config=disp_cfg.rl_value,
        model_version=policy_version,
        extra_meta={
            "forecast_checkpoint_dir": str(checkpoint_dir),
            "forecast_model_version": model_version,
            "nyc_data_dir": str(nyc_data_dir) if nyc_data_dir is not None else None,
            "forbidden_eval_seeds": sorted(forbidden_set),
            "total_replay_transitions": len(replay),
            "data_source": data_source,
            **run_provenance,
        },
    )

    manifest = RunManifest(
        run_id=f"rl_value_train_s{seed}",
        stage="g4_rl_value_train",
        status=RunStatus.SUCCEEDED,
        city_config_hash=city_hash,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha=_git_sha(),
        master_seed=seed,
        policy_name=D_POLICY_NAME,
        data_version=data_source if train_interval is not None else data_version,
        model_version=f"{model_version}+{policy_version}",
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": device,
            "workers": str(workers),
        },
        artifacts={
            "value_net": str(net_path),
            "value_meta": str(meta_path),
        },
        artifact_hashes={
            "value_net": sha256_file(net_path),
            "value_meta": sha256_file(meta_path),
        },
    )
    if run_provenance:
        manifest.environment.update(
            {
                "device_used": actual_device,
                "torch": str(torch.__version__),
                "cuda": str(torch.version.cuda),
            }
        )
    if window_path is not None and window_sha is not None:
        manifest.artifacts["train_windows"] = str(window_path)
        manifest.artifact_hashes["train_windows"] = window_sha
    write_run_manifest(out_root, manifest)

    return {
        "value_net": str(net_path),
        "value_meta": str(meta_path),
        "history": history,
        "total_transitions": total_transitions if extended_run else len(replay),
        **({"train_windows": str(window_path)} if window_path is not None else {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train Policy D ZoneValueNetwork via SMDP semi-gradient TD(0)."
    )
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--policy", choices=("D",), default="D")
    parser.add_argument("--init-checkpoint-dir", help="Warm-start policy D from D v2 weights")
    parser.add_argument("--init-checkpoint-sha256", help="Expected SHA-256 of initial value_net.pt")
    parser.add_argument("--output-dir", default="outputs/nyc_real/rl_value")
    parser.add_argument("--city-config", default="configs/city.yaml")
    parser.add_argument("--dispatch-config", default="configs/dispatch.yaml")
    parser.add_argument("--nyc-data-dir", default=None)
    parser.add_argument(
        "--train-start", help="Inclusive ISO-8601 NYC training cutoff (offset required)"
    )
    parser.add_argument(
        "--train-end", help="Exclusive ISO-8601 NYC training cutoff (offset required)"
    )
    parser.add_argument("--nyc-demand-scale", type=float, default=0.08)
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--train-seed-start", type=int, default=DEFAULT_TRAIN_SEED_START)
    parser.add_argument("--train-seed-end", type=int, default=DEFAULT_TRAIN_SEED_END)
    parser.add_argument("--fleet-sizes", nargs="+", type=int, default=None)
    parser.add_argument("--duration-s", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--episodes-per-iter", type=int, default=96)
    parser.add_argument("--epochs-per-iter", type=int, default=15)
    parser.add_argument("--max-replay-size", type=int, default=DEFAULT_MAX_REPLAY_SIZE)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.92)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--epsilon-start", type=float, default=0.30)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    result = train_rl_value_network(
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        city_config_path=args.city_config,
        dispatch_config_path=args.dispatch_config,
        nyc_data_dir=args.nyc_data_dir,
        nyc_demand_scale=args.nyc_demand_scale,
        scenarios=args.scenarios,
        train_seeds=args.train_seeds,
        train_seed_start=args.train_seed_start,
        train_seed_end=args.train_seed_end,
        fleet_sizes=args.fleet_sizes,
        duration_s=args.duration_s,
        iterations=args.iterations,
        episodes_per_iter=args.episodes_per_iter,
        epochs_per_iter=args.epochs_per_iter,
        max_replay_size=args.max_replay_size,
        batch_size=args.batch_size,
        lr=args.lr,
        gamma=args.gamma,
        tau=args.tau,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        train_start=args.train_start,
        train_end=args.train_end,
        init_checkpoint_dir=args.init_checkpoint_dir,
        init_checkpoint_sha256=args.init_checkpoint_sha256,
    )
    print(
        f"Saved RL value checkpoint to {result['value_net']} "
        f"({result['total_transitions']} transitions)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
