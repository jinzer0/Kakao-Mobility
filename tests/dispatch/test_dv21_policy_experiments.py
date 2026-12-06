"""Standalone development sweep tests; no real data, fit, or GPU required."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from common.errors import SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH, HISTORY_WINDOW_STEPS, NUM_FEATURES
from common.protocols import CallRecord, FleetSnapshot, TaxiStatus, VehicleRole, VehicleSnapshot
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, compute_city_config_hash, load_city_config
from common.storage import sha256_file, write_json, write_parquet
from module1_simulation.engine.roads import RoadGraph
from module1_simulation.engine.world import TrafficWorld
from module2_preprocessing.pipeline import PreprocessingState
from module4_dispatch.policies import DispatchConfig, DriverResponseSettings, MatchingConfig
from module4_dispatch.rl_value import RLValueDispatchPolicy, ZoneValueNetwork
from module4_dispatch.runner import ScenarioForecastProvider, default_scenario_spec
from scripts.dv21_policy_experiments import (
    ARMS,
    Cell,
    DevInterval,
    FixedModels,
    RealData,
    Window,
    arm_configs,
    bin_time,
    run_cell,
    select_windows,
    summarize,
    write_policy_paired_csv,
)


class FixtureValues(ZoneValueNetwork):
    def __init__(self, values: dict[str, float]) -> None:
        super().__init__(hidden_dim=2)
        self.values = tuple(values.get(zone, 0.0) for zone in ZONE_IDS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.values, dtype=x.dtype, device=x.device)


def taxi(graph: RoadGraph, vehicle_id: str, zone: str) -> VehicleSnapshot:
    stop = graph.zone_stop_location(zone)
    x, z, heading, actual_zone = graph.location_to_coords(stop)
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        role=VehicleRole.TAXI,
        status=TaxiStatus.IDLE,
        body_type="sonata_taxi",
        edge_id=stop.edge_id,
        offset_m=stop.offset_m,
        x_m=x,
        z_m=z,
        heading_deg=heading,
        speed_mps=0.0,
        zone_id=actual_zone,
    )


def call(
    graph: RoadGraph, call_id: str, requested_at: datetime, route: tuple[str, str]
) -> CallRecord:
    origin, dest = route
    x, z, _, _ = graph.location_to_coords(graph.zone_stop_location(origin))
    dx, dz, _, _ = graph.location_to_coords(graph.zone_stop_location(dest))
    lat, lon = graph.spatial.unity_to_latlon(x, z)
    dlat, dlon = graph.spatial.unity_to_latlon(dx, dz)
    return CallRecord(
        call_id=call_id,
        requested_at=requested_at.isoformat(),
        origin_zone_id=origin,
        origin_x_m=x,
        origin_z_m=z,
        origin_lat=lat,
        origin_lon=lon,
        origin_geohash=graph.spatial.encode_geohash(lat, lon),
        dest_zone_id=dest,
        dest_x_m=dx,
        dest_z_m=dz,
        dest_lat=dlat,
        dest_lon=dlon,
        dest_geohash=graph.spatial.encode_geohash(dlat, dlon),
        is_test_fixture=True,
    )


@pytest.mark.parametrize("reposition_target", ["(2,1)", "(1,2)"])
def test_matching_ablation_keeps_model_specific_d_reposition_value(reposition_target: str) -> None:
    city = load_city_config()
    graph = RoadGraph(city)
    start = bin_time(141120)
    older = call(graph, "older", start - timedelta(seconds=10), ("(0,0)", "(1,0)"))
    favored = call(graph, "favored", start, ("(0,0)", "(0,1)"))
    snapshot = FleetSnapshot(
        run_id="dv21_ablation_fixture",
        tick=10,
        timestamp=start.isoformat(),
        city_config_hash=compute_city_config_hash(city),
        remaining_budget=50000,
        vehicles=[taxi(graph, "match", "(0,0)"), taxi(graph, "spare", "(2,2)")],
        waiting_call_ids=[older.call_id, favored.call_id],
    )
    model = FixtureValues({"(1,0)": -10.0, "(0,1)": 10.0, reposition_target: 20.0})
    base = DispatchConfig(
        matching=MatchingConfig(max_pickup_eta_s=1.0),
        driver_response=DriverResponseSettings(base_logit=50.0),
    )
    cfgs = arm_configs(base, ("matching_no_value",))
    proposals = {
        arm: RLValueDispatchPolicy(city, config, value_network=model).decide(
            snapshot, [older, favored], None, KeyedRandomContext(master_seed=201)
        )
        for arm, config in cfgs.items()
    }

    assert {
        arm: [(a.vehicle_id, a.call_id) for a in p.assignments] for arm, p in proposals.items()
    } == {"baseline": [("match", "favored")], "matching_no_value": [("match", "older")]}
    for proposal in proposals.values():
        assert [(r.vehicle_id, r.target_zone_id) for r in proposal.repositions] == [
            ("spare", reposition_target)
        ]
        assert proposal.repositions[0].incentive_amount == 5000.0


def test_sweep_uses_the_value_network_after_ablation_and_leaves_empty_latency_undefined() -> None:
    city = load_city_config()
    window = Window("normal", 201, bin_time(141120))
    configs = arm_configs(
        DispatchConfig(driver_response=DriverResponseSettings(base_logit=50.0)),
        ("matching_no_value",),
    )
    model = FixtureValues({"(1,1)": 20.0})
    provider = ScenarioForecastProvider(default_scenario_spec("normal"))

    def history(_at: datetime, _world: TrafficWorld) -> np.ndarray:
        return np.zeros((1, HISTORY_WINDOW_STEPS, NUM_FEATURES), dtype=np.float32)

    rows, pairs = run_cell(
        Cell(window, 3, (), history), FixedModels(city, provider, model, "cpu"), configs
    )

    assert rows[0]["kpis"]["incentives"]["payout_count"] not in (None, 0)
    assert pairs[0]["deltas"]["incentives"]["payout_count"] == 0
    assert pairs[0]["deltas"]["empty_distance"]["reposition_empty_m"] == 0
    assert pairs[0]["deltas"]["dispatch_latency"]["p99_s"] is None
    summary = summarize(pairs)[0]["metrics"]["dispatch_latency.p99_s"]
    assert (summary["n_weeks"], summary["undefined_pairs"], summary["mean_delta"]) == (0, 1, None)


def test_cpu_fixture_pairs_all_arms_and_counts_last_round_censoring(tmp_path: Path) -> None:
    city = load_city_config()
    city_hash = compute_city_config_hash(city)
    graph = RoadGraph(city)
    start = bin_time(141120)
    end = bin_time(141126)
    calls = tuple(
        call(graph, f"fixture_{s}", start + timedelta(seconds=s), ("(0,0)", "(0,1)")).model_copy(
            update={"is_synthetic": False, "is_test_fixture": False}
        )
        for s in (-1, 1, 1799, 1800)
    )
    tables = {
        "calls": pd.DataFrame([c.model_dump() for c in calls]),
        "bin_observations": pd.DataFrame(
            [
                {
                    "bin_start": bin_time(i).isoformat(),
                    "bin_end": bin_time(i + 1).isoformat(),
                    "zone_id": zone,
                    "calls_missing": False,
                }
                for i in range(141120, 141126)
                for zone in ZONE_IDS
            ]
        ),
        "weather": pd.DataFrame(),
        "traffic": pd.DataFrame(),
        "events": pd.DataFrame(),
    }
    hashes = {
        key: sha256_file(write_parquet(tmp_path / f"{key}.parquet", frame))
        for key, frame in tables.items()
    }
    write_json(
        tmp_path / "metadata.json",
        {
            "view_name": "dev",
            "source": "nyc_tlc_yellow_2025_2026",
            "is_synthetic": False,
            "step_s": 300,
            "start_time": bin_time(138528).isoformat(),
            "num_bins": 8640,
            "end_time": bin_time(147168).isoformat(),
            "target_start_time": start.isoformat(),
            "target_end_time": bin_time(147168).isoformat(),
            "city_config_hash": city_hash,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "file_hashes": hashes,
        },
    )
    state = PreprocessingState(
        "1.0.0",
        "standard_v1_train_only",
        FEATURE_SCHEMA_HASH,
        city_hash,
        300,
        (),
        (0.0,) * NUM_FEATURES,
        (1.0,) * NUM_FEATURES,
        (False,) * NUM_FEATURES,
        {},
        (),
        timezone="America/New_York",
    )
    window = Window("normal", 201, start)
    loaded = RealData.load(tmp_path, DevInterval(141120, 141126), city_hash)
    selected, history = loaded.prepare(window, state, 1.0)
    assert window.end == end
    assert [c.call_id for c in selected] == ["fixture_1", "fixture_1799"]
    fixture = ScenarioForecastProvider(default_scenario_spec("normal"))
    rows, pairs = run_cell(
        Cell(window, 3, selected, history),
        FixedModels(city, fixture, FixtureValues({}), "cpu"),
        arm_configs(DispatchConfig(), tuple(ARMS)),
    )

    assert {r["arm"] for r in rows} == set(ARMS)
    assert len(pairs) == len(rows) - 1
    assert len({(p["baseline_run_id"], p["calls_sha256"]) for p in pairs}) == 1
    for row in rows:
        kpis = row["kpis"]
        assert kpis["dispatch_latency"]["assigned_count"] == 2
        assert kpis["dispatch_latency"]["p99_s"] == pytest.approx(28.72)
        assert kpis["service"]["total"] == 2
        assert kpis["service"]["completed"] == 1
        assert kpis["service"]["censored_at_end"] == 1
        assert kpis["service"]["unserved_rate"] == 0.5
        assert kpis["boarded_wait"]["p99_s"] == kpis["boarded_wait"]["mean_s"]
        assert kpis["pickup_distance"]["p95_m"] is not None
        assert kpis["empty_distance"]["deadhead_ratio"] is not None
        assert kpis["incentives"]["paid"] == 0
        assert sum(k.startswith("vehicle:") for k in kpis["driver_take_home"]) == 3
    for pair in pairs:
        assert pair["deltas"]["service"]["censored_at_end"] == 0
        assert pair["cost_per_incremental_completed_ride"] is None
    for summary in summarize(pairs):
        wait = summary["metrics"]["boarded_wait.p99_s"]
        assert wait["mean_delta"] == 0
        assert wait["n_weeks"] == 1
        assert wait["ci_95_low"] is None

    _, wider_pairs = run_cell(
        Cell(window, 5, selected, history),
        FixedModels(city, fixture, FixtureValues({}), "cpu"),
        arm_configs(DispatchConfig(), ("matching_no_value",)),
    )
    output = tmp_path / "mixed_fleets.csv"
    write_policy_paired_csv(output, [pairs[0], wider_pairs[0]])
    with output.open(newline="", encoding="utf-8") as file:
        small, large = csv.DictReader(file)
    assert small["fleet"] == "3" and small["driver_take_home.vehicle:taxi_05"] == ""
    assert large["fleet"] == "5"
    assert (
        float(large["driver_take_home.vehicle:taxi_05"])
        == (wider_pairs[0]["deltas"]["driver_take_home"]["vehicle:taxi_05"])
    )


def test_window_plan_has_shared_seed_keys_and_half_open_development_bounds() -> None:
    bounds = DevInterval(141120, 147168)
    windows = select_windows(bounds)
    assert len(windows) == 60
    assert {(w.scenario, w.seed) for w in windows} == {
        (s, seed)
        for s in (
            "normal",
            "concentrated_demand",
            "rain",
            "announced_event",
            "unannounced_event",
            "obstacle",
        )
        for seed in range(201, 211)
    }
    assert all(
        bin_time(bounds.start_bin) <= w.start < w.end <= bin_time(bounds.end_bin) for w in windows
    )
    for scenario in {w.scenario for w in windows}:
        assert {w.week for w in windows if w.scenario == scenario} == {
            "2026-05-11",
            "2026-05-18",
            "2026-05-25",
        }


@pytest.mark.parametrize(
    "start,end,view",
    [(30240, 36288, "historical"), (144576, 153216, "final"), (144576, 153216, "dev")],
)
def test_real_data_rejects_historical_and_sealed_bundles_before_reading_tables(
    tmp_path: Path, start: int, end: int, view: str
) -> None:
    city_hash = compute_city_config_hash(load_city_config())
    write_json(
        tmp_path / "metadata.json",
        {
            "source": "nyc_tlc_yellow_2025",
            "view_name": view,
            "is_synthetic": False,
            "step_s": 300,
            "start_time": bin_time(start).isoformat(),
            "end_time": bin_time(end).isoformat(),
            "target_start_time": bin_time(start).isoformat(),
            "target_end_time": bin_time(end).isoformat(),
            "num_bins": end - start,
            "city_config_hash": city_hash,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
        },
    )
    with pytest.raises(SchemaValidationError, match="development-only NYC bundle"):
        RealData.load(tmp_path, DevInterval(141120, 147168), city_hash)
