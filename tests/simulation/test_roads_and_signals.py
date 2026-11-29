"""Tests for road graph routing, signal controller, and red-light waiting (V08)."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.errors import NoRouteError, OutOfCityError
from common.protocols import TaxiStatus, VehicleRole
from common.spatial import load_city_config
from common.storage import read_json
from module1_simulation.engine.roads import RoadGraph, RoadLocation
from module1_simulation.engine.signals import SignalController
from module1_simulation.engine.vehicles import VehicleState, step_vehicles

FIXTURES = Path("tests/contracts/fixtures")


def test_road_graph_routing_and_errors() -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)

    # Shortest path from N_0_0 to N_2_2
    edges = graph.shortest_path_edges("N_0_0", "N_2_2")
    assert len(edges) == 4  # 4 Manhattan hops of 100m each

    plan = graph.plan_route(
        RoadLocation(edge_id="E_N0_0_to_N0_1", offset_m=20.0),
        RoadLocation(edge_id="E_N0_1_to_N0_2", offset_m=50.0),
    )
    assert plan.total_distance_m == pytest.approx(130.0)
    assert plan.estimated_time_s == pytest.approx(130.0 / 13.89, rel=1e-4)

    # Out of city rejected
    with pytest.raises(OutOfCityError):
        graph.coords_to_location(-5.0, 50.0)

    # Blocking all outgoing edges from N_0_0 produces NoRouteError
    blocked = {e.edge_id for e in graph.outgoing["N_0_0"]}
    with pytest.raises(NoRouteError):
        graph.shortest_path_edges("N_0_0", "N_2_2", blocked_edges=blocked)


def test_signal_controller_matches_g0_fixture_and_stops_at_red_light() -> None:
    city = load_city_config("configs/city.yaml")
    graph = RoadGraph(city)
    signals = SignalController(city)
    red_fx = read_json(FIXTURES / "red_light_wait.json")

    sig_cfg = next(s for s in signals.signals if s.signal_id == red_fx["signal_id"])
    sig_state = signals.state_for_signal(sig_cfg, tick=red_fx["tick"])
    assert sig_state.ew_state == red_fx["signal_state"]["ew_state"]
    assert sig_state.ns_state == red_fx["signal_state"]["ns_state"]
    assert sig_state.remaining_s == red_fx["signal_state"]["remaining_s"]

    # Place taxi at initial_offset_m=88.0 on E_N1_0_to_N1_1 heading East toward N_1_1
    taxi = VehicleState(
        vehicle_id=red_fx["vehicle_id"],
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id=red_fx["edge_id"],
        offset_m=float(red_fx["initial_offset_m"]),
        status=TaxiStatus.TO_PICKUP,
        target_location=RoadLocation(edge_id="E_N1_1_to_N1_2", offset_m=50.0),
        route_edges=["E_N1_1_to_N1_2"],
    )

    # During red EW phase (ticks 35..40), taxi stops at stop line (92.0m)
    for t in range(35, 42):
        step_vehicles([taxi], graph, signals, [], tick=t, tick_duration_s=1)
        assert taxi.edge_id == red_fx["edge_id"]
        assert taxi.offset_m == pytest.approx(red_fx["expected_stopped_offset_m"])
        assert taxi.speed_mps == pytest.approx(red_fx["expected_speed_mps"])

    # Once cycle wraps to green EW (tick 60 -> phase 0), taxi clears the stop line
    step_vehicles([taxi], graph, signals, [], tick=60, tick_duration_s=1)
    assert taxi.edge_id == "E_N1_1_to_N1_2" or taxi.offset_m > 92.0
