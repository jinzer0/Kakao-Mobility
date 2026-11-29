"""Tests for car-following, obstacles, deadlock, V01 fleet, call lifecycle, and replay."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.errors import InvalidLogError, NoRouteError, RunStatus, SchemaValidationError
from common.protocols import (
    CallRecord,
    DispatchAssignment,
    PassengerStatus,
    PolicyProposal,
    TaxiStatus,
    VehicleRole,
)
from common.replay import load_replay_log
from common.spatial import compute_city_config_hash, load_city_config
from common.storage import read_json, sha256_file
from module1_simulation.engine.roads import RoadGraph, RoadLocation
from module1_simulation.engine.signals import SignalController
from module1_simulation.engine.vehicles import (
    DEFAULT_MIN_HEADWAY_M,
    ObstacleSpec,
    VehicleState,
    build_default_fleet,
    step_vehicles,
)
from module1_simulation.engine.world import EngineConfig, TrafficWorld

FIXTURES = Path("tests/contracts/fixtures")


def test_car_following_prevents_overlap_and_passing() -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)
    signals = SignalController(city)

    leader = VehicleState(
        vehicle_id="taxi_01",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id="E_N0_0_to_N0_1",
        offset_m=40.0,
        lane_index=0,
        status=TaxiStatus.TO_PICKUP,
        max_speed_mps=5.0,
        target_location=RoadLocation(edge_id="E_N0_0_to_N0_1", offset_m=95.0),
    )
    follower = VehicleState(
        vehicle_id="taxi_02",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id="E_N0_0_to_N0_1",
        offset_m=15.0,
        lane_index=0,
        status=TaxiStatus.TO_PICKUP,
        max_speed_mps=13.89,
        target_location=RoadLocation(edge_id="E_N0_0_to_N0_1", offset_m=95.0),
    )

    for tick in range(1, 15):
        step_vehicles([leader, follower], graph, signals, [], tick=tick, tick_duration_s=1)
        assert follower.offset_m <= leader.offset_m - DEFAULT_MIN_HEADWAY_M + 1e-6


def test_obstacle_stop_and_multi_lane_avoidance() -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)
    signals = SignalController(city)

    obs_lane0 = ObstacleSpec(
        obstacle_id="obs_01",
        asset_type="obs_kickboard",
        edge_id="E_N1_0_to_N1_1",
        offset_m=45.0,
        lane_index=0,
        length_m=4.0,
        blocks_lane=True,
    )
    # 1. With lane change disabled, vehicle stops cleanly before obstacle
    stopped_car = VehicleState(
        vehicle_id="taxi_01",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id="E_N1_0_to_N1_1",
        offset_m=20.0,
        lane_index=0,
        status=TaxiStatus.TO_PICKUP,
        allow_lane_change=False,
        target_location=RoadLocation(edge_id="E_N1_0_to_N1_1", offset_m=80.0),
    )
    for t in range(1, 10):
        step_vehicles([stopped_car], graph, signals, [obs_lane0], tick=t, tick_duration_s=1)
    assert stopped_car.offset_m <= obs_lane0.stop_offset() + 1e-6
    assert stopped_car.speed_mps == 0.0

    # 2. With lane change enabled on 2-lane edge, vehicle shifts to lane 1 and passes safely
    avoid_car = VehicleState(
        vehicle_id="taxi_02",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id="E_N1_0_to_N1_1",
        offset_m=30.0,
        lane_index=0,
        status=TaxiStatus.TO_PICKUP,
        allow_lane_change=True,
        target_location=RoadLocation(edge_id="E_N1_0_to_N1_1", offset_m=80.0),
    )
    for t in range(1, 10):
        step_vehicles([avoid_car], graph, signals, [obs_lane0], tick=t, tick_duration_s=1)
    assert avoid_car.lane_index == 1
    assert avoid_car.offset_m > 45.0


def test_deadlock_recovery_and_explicit_failure() -> None:
    city = load_city_config("configs/city.yaml")
    # Block both lanes on E_N0_0_to_N0_1 ahead of vehicle heading to N_0_2
    obstacles = [
        ObstacleSpec(
            obstacle_id="obs_l0",
            asset_type="road_cone_barrier",
            edge_id="E_N0_0_to_N0_1",
            offset_m=60.0,
            lane_index=0,
            length_m=4.0,
            blocks_lane=True,
        ),
        ObstacleSpec(
            obstacle_id="obs_l1",
            asset_type="road_cone_barrier",
            edge_id="E_N0_0_to_N0_1",
            offset_m=60.0,
            lane_index=1,
            length_m=4.0,
            blocks_lane=True,
        ),
    ]
    taxi = VehicleState(
        vehicle_id="taxi_01",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id="E_N0_0_to_N0_1",
        offset_m=50.0,
        lane_index=0,
        status=TaxiStatus.TO_PICKUP,
        target_location=RoadLocation(edge_id="E_N0_1_to_N0_2", offset_m=50.0),
        route_edges=["E_N0_1_to_N0_2"],
    )
    world_fail = TrafficWorld(
        city_config=city,
        run_id="deadlock_fail_test",
        start_time="2026-05-01T18:00:00+09:00",
        vehicles=[taxi],
        obstacles=obstacles,
        engine_config=EngineConfig(deadlock_threshold_ticks=3, deadlock_policy="fail_explicit"),
    )
    with pytest.raises(NoRouteError):
        world_fail.advance_to(10)
    assert world_fail.run_status == RunStatus.FAILED
    assert world_fail.termination_reason is not None
    with pytest.raises(SchemaValidationError):
        world_fail.mark_succeeded()


def test_v01_fleet_counts_and_single_call_lifecycle_and_replay(tmp_path: Path) -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)
    fleet = build_default_fleet(graph, master_seed=42)

    taxis = [v for v in fleet if v.role == VehicleRole.TAXI]
    generals = [v for v in fleet if v.role == VehicleRole.GENERAL]
    avs = [v for v in fleet if v.role == VehicleRole.AUTONOMOUS]
    assert len(taxis) == 3
    assert len(generals) == 20
    assert len(avs) == 1
    assert len({v.vehicle_id for v in fleet}) == 24

    single_call = CallRecord.model_validate(read_json(FIXTURES / "single_call.json"))

    def _make_world(run_id: str) -> TrafficWorld:
        return TrafficWorld(
            city_config=city,
            run_id=run_id,
            start_time="2026-05-01T18:00:00+09:00",
            policy_name="A_baseline",
            master_seed=42,
            calls=[single_call],
            engine_config=EngineConfig(pickup_dwell_s=2, dropoff_dwell_s=2),
        )

    w1 = _make_world("lifecycle_001")
    w2 = _make_world("lifecycle_001")

    for w in (w1, w2):
        snap0 = w.advance_to(0)
        assert single_call.call_id in snap0.waiting_call_ids
        res = w.apply(
            PolicyProposal(
                policy_name="A_baseline",
                tick=0,
                timestamp=snap0.timestamp,
                assignments=[
                    DispatchAssignment(
                        call_id=single_call.call_id,
                        vehicle_id="taxi_01",
                        estimated_pickup_s=15.0,
                    )
                ],
            )
        )
        assert res.accepted_assignments == [single_call.call_id]
        w.advance_to(120)
        w.mark_succeeded()
        assert w.passengers[single_call.call_id].status == PassengerStatus.COMPLETED
        assert w.vehicles["taxi_01"].status == TaxiStatus.IDLE

    p1 = w1.export_replay(tmp_path / "r1.jsonl")
    p2 = w2.export_replay(tmp_path / "r2.jsonl")
    assert sha256_file(p1) == sha256_file(p2)

    city_hash = compute_city_config_hash(city)
    header, frames = load_replay_log(p1, expected_city_config_hash=city_hash)
    assert header.run_id == "lifecycle_001"
    assert len(frames) == 121

    # Corrupt / wrong hash rejected (V14)
    with pytest.raises(InvalidLogError):
        load_replay_log(p1, expected_city_config_hash="f" * 64)


def test_passenger_abandonment_releases_assigned_taxi() -> None:
    city = load_city_config("configs/city.yaml")
    call = CallRecord.model_validate(read_json(FIXTURES / "single_call.json")).model_copy(
        update={"max_wait_s": 5}
    )
    # Place taxi far away so it cannot pick up within 5 seconds
    far_taxi = VehicleState(
        vehicle_id="taxi_01",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id="E_N0_0_to_N0_1",
        offset_m=0.0,
        status=TaxiStatus.IDLE,
    )
    world = TrafficWorld(
        city_config=city,
        run_id="abandon_test",
        start_time="2026-05-01T18:00:00+09:00",
        vehicles=[far_taxi],
        calls=[call],
    )
    snap0 = world.advance_to(0)
    world.apply(
        PolicyProposal(
            policy_name="A_baseline",
            tick=0,
            timestamp=snap0.timestamp,
            assignments=[
                DispatchAssignment(
                    call_id=call.call_id, vehicle_id="taxi_01", estimated_pickup_s=30.0
                )
            ],
        )
    )
    assert world.passengers[call.call_id].status == PassengerStatus.ASSIGNED
    world.advance_to(6)
    assert world.passengers[call.call_id].status == PassengerStatus.CANCELLED
    assert world.vehicles["taxi_01"].status == TaxiStatus.IDLE
    assert world.vehicles["taxi_01"].assigned_call_id is None
