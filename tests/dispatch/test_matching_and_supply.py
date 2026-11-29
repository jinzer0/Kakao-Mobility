"""Tests for nearest-taxi matching, tie-breaking, edge cases, and 30-min supply estimation (V09)."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.protocols import (
    CallRecord,
    FleetSnapshot,
    ForecastBatch,
    TaxiStatus,
    VehicleRole,
    VehicleSnapshot,
)
from common.spatial import ZONE_IDS, compute_city_config_hash, load_city_config
from common.storage import read_json
from module1_simulation.engine.roads import RoadGraph
from module4_dispatch.matching import match_waiting_calls
from module4_dispatch.supply import estimate_supply_and_demand

FIXTURES = Path("tests/contracts/fixtures")


def test_matching_empty_supply_and_zero_demand_fixtures() -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)

    # Empty supply fixture -> 0 assignments
    empty_fx = read_json(FIXTURES / "empty_supply.json")
    snap = FleetSnapshot.model_validate(empty_fx["snapshot"])
    waiting = [CallRecord.model_validate(c) for c in empty_fx["waiting_calls"]]
    res = match_waiting_calls(snap, waiting, graph)
    assert len(res.assignments) == empty_fx["expected_assignments"]

    # Zero demand -> 0 assignments
    idle_snap = snap.model_copy(
        update={
            "vehicles": [
                snap.vehicles[0].model_copy(
                    update={"status": TaxiStatus.IDLE, "assigned_call_id": None}
                )
            ],
            "waiting_call_ids": [],
        }
    )
    res_zero = match_waiting_calls(idle_snap, [], graph)
    assert res_zero.assignments == []


def test_matching_hand_computed_eta_and_deterministic_tie_break() -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)
    city_hash = compute_city_config_hash(city)
    call = CallRecord.model_validate(read_json(FIXTURES / "single_call.json"))
    # Call origin is (150, 150) -> nearest edge E_N1_1_to_N1_2 or E_N2_1_to_N2_2
    # Place taxi_02 and taxi_01 at identical locations to test lexicographic tie-breaking
    v2 = VehicleSnapshot(
        vehicle_id="taxi_02",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        status=TaxiStatus.IDLE,
        edge_id="E_N1_1_to_N1_2",
        offset_m=20.0,
        x_m=120.0,
        z_m=100.0,
        heading_deg=90.0,
        speed_mps=0.0,
        zone_id="(1,1)",
    )
    v1 = v2.model_copy(update={"vehicle_id": "taxi_01"})
    v3 = v2.model_copy(
        update={
            "vehicle_id": "taxi_03",
            "edge_id": "E_N0_0_to_N0_1",
            "x_m": 20.0,
            "z_m": 0.0,
            "zone_id": "(0,0)",
        }
    )

    snap = FleetSnapshot(
        run_id="tie_test",
        tick=0,
        timestamp="2026-05-01T18:00:00+09:00",
        city_config_hash=city_hash,
        vehicles=[v2, v3, v1],  # unsorted input order
        waiting_call_ids=[call.call_id],
        remaining_budget=0.0,
    )
    res = match_waiting_calls(snap, [call], graph)
    assert len(res.assignments) == 1
    assert res.assignments[0].vehicle_id == "taxi_01"  # taxi_01 beats taxi_02 deterministically

    # Out-of-city call rejected cleanly
    bad_call = call.model_copy(update={"call_id": "call_ooc", "origin_x_m": -50.0})
    res_ooc = match_waiting_calls(snap, [bad_call], graph)
    assert res_ooc.assignments == []
    assert res_ooc.rejected_calls["call_ooc"] == "out_of_city_origin"


def test_supply_estimation_no_double_counting_repositioning_taxis() -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)
    city_hash = compute_city_config_hash(city)
    fc = ForecastBatch.model_validate(read_json(FIXTURES / "forecast_sample.json"))

    # 1 idle in (0,0), 1 repositioning from (0,0) to (2,2), 1 busy in (1,1)
    taxis = [
        VehicleSnapshot(
            vehicle_id="taxi_01",
            role=VehicleRole.TAXI,
            body_type="sonata_taxi",
            status=TaxiStatus.IDLE,
            edge_id="E_N0_0_to_N0_1",
            offset_m=50.0,
            x_m=50.0,
            z_m=0.0,
            heading_deg=90.0,
            speed_mps=0.0,
            zone_id="(0,0)",
        ),
        VehicleSnapshot(
            vehicle_id="taxi_02",
            role=VehicleRole.TAXI,
            body_type="sonata_taxi",
            status=TaxiStatus.REPOSITIONING,
            edge_id="E_N0_0_to_N0_1",
            offset_m=60.0,
            x_m=60.0,
            z_m=0.0,
            heading_deg=90.0,
            speed_mps=10.0,
            zone_id="(0,0)",
            reposition_target_zone="(2,2)",
            available_at_tick=30,
        ),
        VehicleSnapshot(
            vehicle_id="taxi_03",
            role=VehicleRole.TAXI,
            body_type="sonata_taxi",
            status=TaxiStatus.OCCUPIED,
            edge_id="E_N1_1_to_N1_2",
            offset_m=50.0,
            x_m=150.0,
            z_m=100.0,
            heading_deg=90.0,
            speed_mps=10.0,
            zone_id="(1,1)",
            assigned_call_id="call_001",
            available_at_tick=90,
        ),
    ]
    snap = FleetSnapshot(
        run_id="supply_test",
        tick=0,
        timestamp="2026-05-01T18:00:00+09:00",
        city_config_hash=city_hash,
        vehicles=taxis,
        waiting_call_ids=[],
        remaining_budget=1000.0,
    )
    est = estimate_supply_and_demand(snap, fc, graph, horizon_s=1800.0, avg_service_time_s=900.0)

    # Forecast sample has [1, 2, ..., 9] repeated 6 times -> D_z = 6 * (idx + 1)
    assert est.demand_30m["(0,0)"] == pytest.approx(6.0)
    assert est.demand_30m["(2,2)"] == pytest.approx(54.0)

    # taxi_02 MUST be counted in (2,2) ONLY, NOT in (0,0)!
    assert est.idle_taxis["(0,0)"] == 1
    assert est.repositioning_taxis["(0,0)"] == 0
    assert est.repositioning_taxis["(2,2)"] == 1
    assert est.busy_taxis["(1,1)"] == 1
    assert (
        sum(est.idle_taxis.values())
        + sum(est.repositioning_taxis.values())
        + sum(est.busy_taxis.values())
        == 3
    )

    # Exact hand-calculated capacities:
    # (0,0): taxi_01 idle -> 1800 / 900 = 2.0
    # (2,2): taxi_02 available at tick 30 -> (1800 - 30) / 900 = 1770 / 900
    # (1,1): taxi_03 available at tick 90 -> (1800 - 90) / 900 = 1710 / 900
    assert est.capacity_30m["(0,0)"] == pytest.approx(2.0)
    assert est.capacity_30m["(2,2)"] == pytest.approx(1770.0 / 900.0)
    assert est.capacity_30m["(1,1)"] == pytest.approx(1710.0 / 900.0)
    for zid in ZONE_IDS:
        if zid not in ("(0,0)", "(1,1)", "(2,2)"):
            assert est.capacity_30m[zid] == 0.0
