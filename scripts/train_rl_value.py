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
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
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
from common.storage import read_json, read_parquet, sha256_file
from module1_simulation.engine.vehicles import ObstacleSpec
from module1_simulation.engine.world import TrafficWorld
from module2_preprocessing.pipeline import PreprocessingState, build_inference_tensor
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.policies import DispatchConfig, load_dispatch_config
from module4_dispatch.rl_value import (
    RL_NUM_ZONE_FEATURES,
    ReplayBuffer,
    SMDPTransition,
    ZoneValueNetwork,
    collect_smdp_transitions,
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
        train_lo_utc = pd.Timestamp(self.train_earliest_dt).tz_convert("UTC")
        test_utc = pd.Timestamp(self.test_start_dt).tz_convert("UTC")
        rain_w = obs_w.loc[(w_ts >= train_lo_utc) & (w_ts < test_utc) & (obs_w["precip_mm"] > 0.0)]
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
        lo_local = self.train_earliest_dt.astimezone(self.tz)
        hi_local = self.test_start_dt.astimezone(self.tz)

        days: list[datetime] = []
        cur = datetime(lo_local.year, lo_local.month, lo_local.day, tzinfo=self.tz)
        while cur + timedelta(days=1) <= hi_local:
            if cur >= lo_local:
                days.append(cur)
            cur += timedelta(days=1)
        if not days:
            days = [lo_local]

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

        if win_start < self.start_dt:
            win_start = self.start_dt
        if win_start + timedelta(seconds=duration_s) > self.test_start_dt:
            win_start = max(self.start_dt, self.test_start_dt - timedelta(seconds=duration_s))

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


_TRAIN_WORKER_STATE: dict[str, Any] = {}


def _init_train_worker(
    checkpoint_dir: str,
    city_config_path: str,
    dispatch_config_path: str,
    nyc_data_dir: str | None,
    nyc_demand_scale: float,
    device: str,
) -> None:
    torch.set_num_threads(1)
    city_cfg = load_city_config(city_config_path)
    disp_cfg = load_dispatch_config(dispatch_config_path)
    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device=device)
    demand_scale = float(nyc_demand_scale) if nyc_data_dir is not None else 1.0
    provider = RealModelGuardProvider(raw_provider, demand_scale=demand_scale)
    nyc_ctx = (
        _NYCTrainWindowContext(Path(nyc_data_dir), city_config_path)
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
        }
    )


def _run_rollout_task(
    task: tuple[ScenarioName, int, int, int, float, dict[str, Any]],
) -> tuple[list[SMDPTransition], dict[str, float]]:
    scen_name, seed, num_taxis, duration_s, epsilon, state_dict = task
    state = _TRAIN_WORKER_STATE
    city_cfg: CityConfig = state["city_cfg"]
    disp_cfg: DispatchConfig = state["disp_cfg"]
    provider: RealModelGuardProvider = state["provider"]
    demand_scale: float = state["demand_scale"]
    nyc_ctx: _NYCTrainWindowContext | None = state["nyc_ctx"]

    net = ZoneValueNetwork(input_dim=RL_NUM_ZONE_FEATURES, hidden_dim=64)
    net.load_state_dict(state_dict)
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

    return collect_smdp_transitions(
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
        raise SchemaValidationError(
            f"Training seeds overlap forbidden evaluation seeds: {overlap}"
        )
    if not train_seed_list:
        raise SchemaValidationError("train_seeds must be non-empty")
    if max_replay_size <= 0:
        raise SchemaValidationError(f"max_replay_size must be > 0, got {max_replay_size}")

    city_cfg = load_city_config(city_config_path)
    city_hash = compute_city_config_hash(city_cfg)
    disp_cfg = load_dispatch_config(dispatch_config_path)
    sim_duration = int(duration_s if duration_s is not None else disp_cfg.experiment.duration_s)
    scen_list: list[ScenarioName] = list(
        scenarios or disp_cfg.experiment.scenarios  # type: ignore[arg-type]
    )
    if fleet_sizes is not None:
        fleet_list = [int(n) for n in fleet_sizes]
    elif nyc_data_dir is not None:
        fleet_list = [3, 5, 10]
    else:
        fleet_list = [3, 5]

    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device="cpu")
    model_version = raw_provider.model_version
    data_version = raw_provider.data_version

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    torch_device = torch.device(device)

    online_net = ZoneValueNetwork(input_dim=RL_NUM_ZONE_FEATURES, hidden_dim=64).to(torch_device)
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

    pool: ProcessPoolExecutor | None = None
    if workers > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp_ctx,
            initializer=_init_train_worker,
            initargs=(
                str(checkpoint_dir),
                str(city_config_path),
                str(dispatch_config_path),
                str(nyc_data_dir) if nyc_data_dir is not None else None,
                float(nyc_demand_scale),
                "cpu",
            ),
        )
    else:
        _init_train_worker(
            str(checkpoint_dir),
            str(city_config_path),
            str(dispatch_config_path),
            str(nyc_data_dir) if nyc_data_dir is not None else None,
            float(nyc_demand_scale),
            "cpu",
        )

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
            for trans, stats in results:
                replay.extend(trans)
                iter_transitions += len(trans)
                iter_completed += stats["completed_calls"]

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
        model_version="rl_value_smdp_v2",
        extra_meta={
            "forecast_checkpoint_dir": str(checkpoint_dir),
            "forecast_model_version": model_version,
            "nyc_data_dir": str(nyc_data_dir) if nyc_data_dir is not None else None,
            "forbidden_eval_seeds": sorted(forbidden_set),
            "total_replay_transitions": len(replay),
            "data_source": "nyc_tlc_yellow_2025" if nyc_data_dir is not None else "synthetic",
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
        policy_name="D_rl_value_dispatch",
        data_version=data_version,
        model_version=f"{model_version}+rl_value_smdp_v2",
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
    write_run_manifest(out_root, manifest)

    return {
        "value_net": str(net_path),
        "value_meta": str(meta_path),
        "history": history,
        "total_transitions": len(replay),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train Policy D ZoneValueNetwork via SMDP semi-gradient TD(0)."
    )
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/nyc_real/rl_value")
    parser.add_argument("--city-config", default="configs/city.yaml")
    parser.add_argument("--dispatch-config", default="configs/dispatch.yaml")
    parser.add_argument("--nyc-data-dir", default=None)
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
    )
    print(
        f"Saved RL value checkpoint to {result['value_net']} "
        f"({result['total_transitions']} transitions)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
