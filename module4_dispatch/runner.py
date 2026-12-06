"""Closed-loop scenario runner for policies A/B/C supporting any ForecastProvider."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np

from common.features import FEATURE_SCHEMA_HASH, HISTORY_WINDOW_STEPS, NUM_FEATURES, NUM_ZONES
from common.ids_time import parse_kst_timestamp
from common.protocols import CallRecord, ForecastBatch, ForecastProvider
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, ZONE_INDEX, CityConfig, SpatialTransformer
from common.storage import sha256_file
from module1_simulation.engine.roads import RoadGraph
from module1_simulation.engine.vehicles import (
    ObstacleSpec,
    build_default_fleet,
    fully_blocked_edges,
)
from module1_simulation.engine.world import EngineConfig, TrafficWorld
from module4_dispatch.driver_response import SensitivityLevel
from module4_dispatch.metrics import (
    DispatchKPIs,
    PairedComparisonResult,
    compute_dispatch_kpis,
    paired_difference_ci,
)
from module4_dispatch.policies import DispatchConfig, build_policy

ScenarioName = Literal[
    "normal",
    "concentrated_demand",
    "rain",
    "announced_event",
    "unannounced_event",
    "obstacle",
]
PolicyName = Literal[
    "A_baseline",
    "B_reposition_zero_bonus",
    "C_dynamic_incentive",
    "D_rl_value_dispatch",
]


@dataclass(frozen=True)
class ScenarioSpec:
    """Exogenous scenario parameters shared identically across Policies A, B, and C."""

    name: ScenarioName
    start_time: str = "2026-05-01T18:00:00+09:00"
    duration_s: int = 1800
    call_rate_per_min: float = 0.7
    hotspot_zone: str = "(2,2)"
    hotspot_share: float = 0.25
    weather_rain_mm: float = 0.0
    announced_event: bool = False
    unannounced_event: bool = False
    speed_scale: float = 1.0
    obstacles: tuple[ObstacleSpec, ...] = ()
    num_taxis: int = 3


def default_scenario_spec(name: ScenarioName, *, num_taxis: int = 3) -> ScenarioSpec:
    """Return canonical configuration for one of the 6 base benchmark scenarios."""
    if name == "normal":
        return ScenarioSpec(
            name="normal", call_rate_per_min=0.75, hotspot_share=0.2, num_taxis=num_taxis
        )
    if name == "concentrated_demand":
        return ScenarioSpec(
            name="concentrated_demand",
            call_rate_per_min=0.95,
            hotspot_zone="(2,2)",
            hotspot_share=0.75,
            num_taxis=num_taxis,
        )
    if name == "rain":
        return ScenarioSpec(
            name="rain",
            call_rate_per_min=1.0,
            hotspot_zone="(1,1)",
            hotspot_share=0.45,
            weather_rain_mm=12.0,
            speed_scale=0.82,
            num_taxis=num_taxis,
        )
    if name == "announced_event":
        return ScenarioSpec(
            name="announced_event",
            call_rate_per_min=1.05,
            hotspot_zone="(2,1)",
            hotspot_share=0.7,
            announced_event=True,
            num_taxis=num_taxis,
        )
    if name == "unannounced_event":
        return ScenarioSpec(
            name="unannounced_event",
            call_rate_per_min=1.05,
            hotspot_zone="(0,2)",
            hotspot_share=0.7,
            unannounced_event=True,
            num_taxis=num_taxis,
        )
    if name == "obstacle":
        obs = (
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
        return ScenarioSpec(
            name="obstacle",
            call_rate_per_min=0.8,
            hotspot_zone="(1,1)",
            hotspot_share=0.4,
            obstacles=obs,
            num_taxis=num_taxis,
        )
    raise ValueError(f"Unknown scenario name: {name!r}")


def generate_scenario_calls(
    city_config: CityConfig,
    scenario: ScenarioSpec,
    *,
    master_seed: int,
) -> list[CallRecord]:
    """Generate deterministic exogenous calls for a ScenarioSpec and master_seed."""
    rng = KeyedRandomContext(
        master_seed=master_seed, namespace=f"scenario_{scenario.name}"
    ).generator_for(
        vehicle_id="exogenous_calls",
        decision_tick=0,
        event_type="call_stream",
    )
    spatial = SpatialTransformer(city_config)
    road_graph = RoadGraph(city_config)
    start_dt = parse_kst_timestamp(scenario.start_time)

    n_minutes = max(1, scenario.duration_s // 60)
    calls: list[CallRecord] = []
    call_idx = 0
    hotspot_idx = ZONE_INDEX[scenario.hotspot_zone]
    other_prob = (1.0 - scenario.hotspot_share) / (NUM_ZONES - 1)
    probs = np.full(NUM_ZONES, other_prob, dtype=np.float64)
    probs[hotspot_idx] = scenario.hotspot_share
    probs /= probs.sum()

    for minute in range(n_minutes):
        rate = scenario.call_rate_per_min
        # For unannounced event, surge appears in the second half of the scenario
        if scenario.unannounced_event and minute >= n_minutes // 2:
            rate *= 1.6
        n_calls = int(rng.poisson(rate))
        for _ in range(n_calls):
            call_idx += 1
            sec_offset = minute * 60 + int(rng.integers(0, 60))
            if sec_offset >= scenario.duration_s:
                continue
            req_dt = start_dt + timedelta(seconds=sec_offset)
            orig_z_idx = int(rng.choice(NUM_ZONES, p=probs))
            dest_z_idx = int(rng.integers(0, NUM_ZONES))
            orig_zid = ZONE_IDS[orig_z_idx]
            dest_zid = ZONE_IDS[dest_z_idx]

            orig_stop = road_graph.stops_by_zone[orig_zid]
            dest_stop = road_graph.stops_by_zone[dest_zid]
            ox = float(orig_stop.x_m)
            oz = float(orig_stop.z_m)
            dx = float(dest_stop.x_m)
            dz = float(dest_stop.z_m)
            olat, olon = spatial.unity_to_latlon(ox, oz)
            dlat, dlon = spatial.unity_to_latlon(dx, dz)

            calls.append(
                CallRecord(
                    call_id=f"call_{scenario.name}_{master_seed}_{call_idx:04d}",
                    requested_at=req_dt.isoformat(),
                    origin_x_m=ox,
                    origin_z_m=oz,
                    origin_lat=olat,
                    origin_lon=olon,
                    origin_zone_id=orig_zid,
                    origin_geohash=spatial.encode_geohash(olat, olon),
                    dest_x_m=dx,
                    dest_z_m=dz,
                    dest_lat=dlat,
                    dest_lon=dlon,
                    dest_zone_id=dest_zid,
                    dest_geohash=spatial.encode_geohash(dlat, dlon),
                    max_wait_s=600,
                    is_synthetic=True,
                    is_test_fixture=False,
                    seed=master_seed,
                )
            )
    calls.sort(key=lambda c: (c.requested_at, c.call_id))
    return calls


class ScenarioForecastProvider(ForecastProvider):
    """Lightweight ForecastProvider fixture/heuristic for standalone W2 tests & demos.

    In G3/G4 integration, pass W1's trained LSTM/GRU ForecastProvider directly instead.
    """

    def __init__(
        self, scenario: ScenarioSpec, *, model_version: str = "w2_fixture_forecaster_v1"
    ) -> None:
        self.scenario = scenario
        self.model_version = model_version

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Mapping[str, Any] | None = None,
    ) -> ForecastBatch:
        del known_external
        base_per_step = (self.scenario.call_rate_per_min * 5.0) / float(NUM_ZONES)
        step_vec = np.full(NUM_ZONES, base_per_step * 0.8, dtype=np.float64)
        hotspot_idx = ZONE_INDEX[self.scenario.hotspot_zone]
        # Announced events & known concentrated demand are reflected in forecast;
        # unannounced events are NOT anticipated in advance before observations rise.
        if self.scenario.announced_event or self.scenario.name in ("concentrated_demand", "rain"):
            step_vec[hotspot_idx] = (
                self.scenario.call_rate_per_min * 5.0 * self.scenario.hotspot_share
            )
        elif history.shape == (1, HISTORY_WINDOW_STEPS, NUM_FEATURES):
            # Blend recent observed demand from history tensor (calls_count is index 0 per zone)
            recent_counts = history[0, -3:, 0 : NUM_ZONES * 12 : 12].mean(axis=0)
            step_vec = np.maximum(step_vec, recent_counts.astype(np.float64))

        preds = [[step_vec.tolist() for _ in range(6)]]
        return ForecastBatch(
            issued_at=[as_of.isoformat()],
            predictions=preds,
            step_s=300,
            zone_order=list(ZONE_IDS),
            model_version=self.model_version,
            data_version=f"scenario_{self.scenario.name}",
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            is_test_fixture=True,
        )


@dataclass(frozen=True)
class SimulationRunResult:
    """Complete artifacts and KPIs from a closed-loop simulation run."""

    run_id: str
    scenario_name: str
    policy_name: PolicyName
    master_seed: int
    kpis: DispatchKPIs
    replay_path: Path | None
    replay_sha256: str | None
    remaining_budget: float
    spent_budget: float
    reserved_budget: float


def build_history_tensor_from_counts(
    zone_step_counts: Sequence[np.ndarray],
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Build a valid [1, 24, 120] float32 feature tensor from recent 5-min zone counts."""
    tensor = np.zeros((1, HISTORY_WINDOW_STEPS, NUM_FEATURES), dtype=np.float32)
    recent = list(zone_step_counts)[-HISTORY_WINDOW_STEPS:]
    offset = HISTORY_WINDOW_STEPS - len(recent)
    for t_idx, vec in enumerate(recent):
        for z_idx in range(NUM_ZONES):
            tensor[0, offset + t_idx, z_idx * 12] = float(vec[z_idx])
    return tensor


def run_closed_loop(
    *,
    city_config: CityConfig,
    scenario: ScenarioSpec,
    policy_name: PolicyName,
    master_seed: int,
    run_id: str,
    dispatch_config: DispatchConfig | None = None,
    forecast_provider: ForecastProvider | None = None,
    calls: Sequence[CallRecord] | None = None,
    replay_output_path: Path | str | None = None,
    history_builder: Any | None = None,
    rl_checkpoint_dir: Path | str | None = None,
    value_network: Any | None = None,
    device: str = "cpu",
) -> SimulationRunResult:
    """Run a full closed-loop TrafficWorld + ForecastProvider + DispatchPolicy simulation.

    Supports any ForecastProvider (W1 real LSTM/GRU or fixture provider).
    Shares identical exogenous calls, fleet initial positions, obstacles, and KeyedRandomContext
    across Policy A, B, C, and D.
    """
    cfg = dispatch_config or DispatchConfig()
    road_graph = RoadGraph(city_config)
    fleet = build_default_fleet(
        road_graph,
        num_taxis=scenario.num_taxis,
        master_seed=master_seed,
    )
    if scenario.speed_scale != 1.0:
        for v in fleet:
            v.max_speed_mps *= scenario.speed_scale

    exogenous_calls = (
        list(calls)
        if calls is not None
        else generate_scenario_calls(city_config, scenario, master_seed=master_seed)
    )
    engine_cfg = EngineConfig(
        pickup_dwell_s=cfg.experiment.pickup_dwell_s,
        dropoff_dwell_s=cfg.experiment.dropoff_dwell_s,
        reposition_cooldown_s=cfg.reposition.cooldown_s,
        allow_dispatch_while_repositioning=cfg.matching.allow_dispatch_while_repositioning,
    )
    world = TrafficWorld(
        city_config=city_config,
        run_id=run_id,
        start_time=scenario.start_time,
        policy_name=policy_name,
        master_seed=master_seed,
        total_budget=cfg.incentives.total_budget,
        vehicles=fleet,
        obstacles=list(scenario.obstacles),
        calls=exogenous_calls,
        engine_config=engine_cfg,
    )
    blocked = fully_blocked_edges(road_graph, list(scenario.obstacles))
    policy = build_policy(
        policy_name,
        city_config,
        cfg,
        blocked_edges=blocked,
        rl_checkpoint_dir=rl_checkpoint_dir,
        value_network=value_network,
        device=device,
    )
    provider: ForecastProvider = forecast_provider or ScenarioForecastProvider(scenario)
    rng_ctx = KeyedRandomContext(master_seed=master_seed)

    dt_s = city_config.simulation_clock.tick_duration_s
    total_ticks = scenario.duration_s // dt_s
    decision_stride = max(1, cfg.experiment.decision_interval_s // dt_s)
    forecast_stride = max(1, cfg.experiment.forecast_interval_s // dt_s)

    # Track completed 5-min observation counts per zone for closed-loop history input
    bucket_counts = [np.zeros(NUM_ZONES, dtype=np.float32)]
    seen_in_bucket: set[str] = set()
    current_forecast: ForecastBatch | None = None

    for tick in range(0, total_ticks + 1, decision_stride):
        snap = world.advance_to(tick)

        # Update completed 5-min bucket observations strictly up to current tick
        for cid, pax in world.passengers.items():
            if cid not in seen_in_bucket and pax.requested_tick <= tick:
                seen_in_bucket.add(cid)
                z_idx = ZONE_INDEX[pax.call_record.origin_zone_id]
                bucket_counts[-1][z_idx] += 1.0

        if tick % forecast_stride == 0 or current_forecast is None:
            as_of_dt = world.clock.tick_to_datetime(tick)
            hist_tensor = (
                history_builder(as_of_dt, world)
                if history_builder is not None
                else build_history_tensor_from_counts(bucket_counts)
            )
            current_forecast = provider.predict(as_of_dt, hist_tensor, known_external=None)
            if tick > 0 and tick % forecast_stride == 0:
                bucket_counts.append(np.zeros(NUM_ZONES, dtype=np.float32))

        proposal = policy.decide(snap, world.waiting_calls(), current_forecast, rng_ctx)
        for rej_vid, rej_zone, rej_amt in policy.last_rejected_offers:
            world.record_incentive_offer_rejection(
                vehicle_id=rej_vid,
                target_zone_id=rej_zone,
                amount=rej_amt,
            )
        world.apply(proposal)
        world.update_zone_hud_from_proposal(
            proposal=proposal,
            forecast=current_forecast,
            estimated_supply_by_zone=(
                policy.last_supply_estimate.capacity_30m
                if policy.last_supply_estimate is not None
                else None
            ),
        )

    world.mark_succeeded()
    replay_path: Path | None = None
    replay_hash: str | None = None
    if replay_output_path is not None:
        replay_path = world.export_replay(replay_output_path)
        replay_hash = sha256_file(replay_path)

    kpis = compute_dispatch_kpis(world)
    return SimulationRunResult(
        run_id=run_id,
        scenario_name=scenario.name,
        policy_name=policy_name,
        master_seed=master_seed,
        kpis=kpis,
        replay_path=replay_path,
        replay_sha256=replay_hash,
        remaining_budget=world.remaining_budget,
        spent_budget=world.spent_budget,
        reserved_budget=world.reserved_budget,
    )


@dataclass
class BenchmarkSuiteResult:
    """Aggregated multi-seed A/B/C comparison across scenarios and sensitivity sweeps."""

    runs: list[SimulationRunResult] = field(default_factory=list)
    comparisons: dict[str, list[PairedComparisonResult]] = field(default_factory=dict)


def run_benchmark_suite(
    *,
    city_config: CityConfig,
    dispatch_config: DispatchConfig | None = None,
    scenarios: Sequence[ScenarioName] | None = None,
    seeds: Sequence[int] | None = None,
    policies: Sequence[PolicyName] = (
        "A_baseline",
        "B_reposition_zero_bonus",
        "C_dynamic_incentive",
    ),
    forecast_provider_factory: Any | None = None,
    sensitivity_levels: Sequence[SensitivityLevel] | None = None,
    output_dir: Path | str | None = None,
    rl_checkpoint_dir: Path | str | None = None,
    value_network: Any | None = None,
) -> BenchmarkSuiteResult:
    """Run paired multi-seed experiments for Coordinator/W2 G3/G4 evaluation."""
    cfg = dispatch_config or DispatchConfig()
    scen_list = list(scenarios or cfg.experiment.scenarios)
    seed_list = list(seeds or cfg.experiment.default_seeds)
    sens_list = list(sensitivity_levels or [cfg.driver_response.sensitivity])

    suite = BenchmarkSuiteResult()
    out_root = Path(output_dir) if output_dir is not None else None

    for sens in sens_list:
        sens_cfg = cfg.model_copy(
            update={"driver_response": cfg.driver_response.model_copy(update={"sensitivity": sens})}
        )
        for scen_name in scen_list:
            scen_spec = default_scenario_spec(scen_name)  # type: ignore[arg-type]
            by_policy: dict[PolicyName, list[DispatchKPIs]] = {p: [] for p in policies}

            for seed in seed_list:
                calls = generate_scenario_calls(city_config, scen_spec, master_seed=seed)
                provider = (
                    forecast_provider_factory(scen_spec, seed)
                    if forecast_provider_factory is not None
                    else ScenarioForecastProvider(scen_spec)
                )
                for pol in policies:
                    run_id = f"{scen_name}_{sens}_{pol}_s{seed}"
                    replay_p = (
                        out_root / "replays" / f"{run_id}.jsonl" if out_root is not None else None
                    )
                    res = run_closed_loop(
                        city_config=city_config,
                        scenario=scen_spec,
                        policy_name=pol,
                        master_seed=seed,
                        run_id=run_id,
                        dispatch_config=sens_cfg,
                        forecast_provider=provider,
                        calls=calls,
                        replay_output_path=replay_p,
                        rl_checkpoint_dir=rl_checkpoint_dir,
                        value_network=value_network,
                    )
                    suite.runs.append(res)
                    by_policy[pol].append(res.kpis)

            if "B_reposition_zero_bonus" in by_policy and "C_dynamic_incentive" in by_policy:
                b_list = by_policy["B_reposition_zero_bonus"]
                c_list = by_policy["C_dynamic_incentive"]
                key = f"{scen_name}:{sens}:C_minus_B"
                suite.comparisons[key] = [
                    paired_difference_ci(
                        [k.mean_wait_s for k in c_list],
                        [k.mean_wait_s for k in b_list],
                        metric_name="mean_wait_s",
                    ),
                    paired_difference_ci(
                        [k.unserved_rate for k in c_list],
                        [k.unserved_rate for k in b_list],
                        metric_name="unserved_rate",
                    ),
                    paired_difference_ci(
                        [k.empty_distance_m for k in c_list],
                        [k.empty_distance_m for k in b_list],
                        metric_name="empty_distance_m",
                    ),
                    paired_difference_ci(
                        [k.total_incentive_cost for k in c_list],
                        [k.total_incentive_cost for k in b_list],
                        metric_name="total_incentive_cost",
                    ),
                ]
    return suite


def override_scenario_duration(spec: ScenarioSpec, duration_s: int) -> ScenarioSpec:
    """Return a copy of ScenarioSpec with an updated duration_s."""
    return dataclasses.replace(spec, duration_s=duration_s)
