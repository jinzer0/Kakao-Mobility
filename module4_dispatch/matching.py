"""Nearest-taxi road-ETA matching with deterministic tie-breaking and edge-case handling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from common.errors import NoRouteError, OutOfCityError
from common.protocols import (
    CallRecord,
    DispatchAssignment,
    FleetSnapshot,
    TaxiStatus,
    VehicleRole,
    VehicleSnapshot,
)
from module1_simulation.engine.roads import RoadGraph, RoadLocation


@dataclass
class MatchingResult:
    """Outcome of reactive call-to-taxi matching for a single decision tick."""

    assignments: list[DispatchAssignment] = field(default_factory=list)
    rejected_calls: dict[str, str] = field(default_factory=dict)
    assigned_vehicle_ids: set[str] = field(default_factory=set)


def match_waiting_calls(
    snapshot: FleetSnapshot,
    waiting_calls: Sequence[CallRecord],
    road_graph: RoadGraph,
    *,
    max_pickup_eta_s: float | None = None,
    blocked_edges: set[str] | None = None,
    taxi_speed_mps: float = 13.89,
) -> MatchingResult:
    """Match waiting calls to idle taxis minimizing road pickup ETA.

    - Handles zero calls, zero idle taxis, out-of-city coordinates, and no-route edges.
    - Never double-assigns a taxi or a call.
    - Breaks ties deterministically by (eta_s, distance_m, vehicle_id).
    """
    result = MatchingResult()
    if not waiting_calls:
        return result

    idle_taxis: list[VehicleSnapshot] = [
        v
        for v in snapshot.vehicles
        if v.role == VehicleRole.TAXI and v.status == TaxiStatus.IDLE and v.assigned_call_id is None
    ]
    if not idle_taxis:
        return result

    available_by_id: dict[str, VehicleSnapshot] = {v.vehicle_id: v for v in idle_taxis}
    ordered_calls = sorted(waiting_calls, key=lambda c: (c.requested_at, c.call_id))

    for call in ordered_calls:
        if not available_by_id:
            break
        if not road_graph.spatial.is_in_city(call.origin_x_m, call.origin_z_m):
            result.rejected_calls[call.call_id] = "out_of_city_origin"
            continue
        if not road_graph.spatial.is_in_city(call.dest_x_m, call.dest_z_m):
            result.rejected_calls[call.call_id] = "out_of_city_dest"
            continue

        try:
            pickup_loc = road_graph.coords_to_location(
                call.origin_x_m,
                call.origin_z_m,
                preferred_zone_id=call.origin_zone_id,
            )
            dropoff_loc = road_graph.coords_to_location(
                call.dest_x_m,
                call.dest_z_m,
                preferred_zone_id=call.dest_zone_id,
            )
            road_graph.plan_route(
                pickup_loc,
                dropoff_loc,
                speed_mps=taxi_speed_mps,
                blocked_edges=blocked_edges,
            )
        except (OutOfCityError, NoRouteError):
            result.rejected_calls[call.call_id] = "no_route_trip"
            continue

        best_key: tuple[float, float, str] | None = None
        best_eta: float = 0.0
        best_vid: str | None = None

        for vid in sorted(available_by_id.keys()):
            taxi = available_by_id[vid]
            taxi_loc = RoadLocation(edge_id=taxi.edge_id, offset_m=taxi.offset_m)
            try:
                plan = road_graph.plan_route(
                    taxi_loc,
                    pickup_loc,
                    speed_mps=taxi_speed_mps,
                    blocked_edges=blocked_edges,
                )
            except NoRouteError:
                continue
            eta_s = plan.estimated_time_s
            if max_pickup_eta_s is not None and eta_s > max_pickup_eta_s:
                continue
            cand_key = (round(eta_s, 6), round(plan.total_distance_m, 6), vid)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_eta = eta_s
                best_vid = vid

        if best_vid is not None:
            result.assignments.append(
                DispatchAssignment(
                    call_id=call.call_id,
                    vehicle_id=best_vid,
                    estimated_pickup_s=float(best_eta),
                )
            )
            result.assigned_vehicle_ids.add(best_vid)
            del available_by_id[best_vid]

    return result
