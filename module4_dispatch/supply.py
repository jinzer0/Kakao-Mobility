"""30-minute zone demand and service-capacity estimation without double-counting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from common.protocols import FleetSnapshot, ForecastBatch, TaxiStatus, VehicleRole
from common.spatial import ZONE_IDS
from module1_simulation.engine.roads import RoadGraph, RoadLocation


@dataclass(frozen=True)
class SupplyDemandEstimate:
    """Aligned 30-minute demand D_z, service capacity C_z, and idle taxi counts per zone."""

    demand_30m: dict[str, float]
    capacity_30m: dict[str, float]
    idle_taxis: dict[str, int]
    repositioning_taxis: dict[str, int]
    busy_taxis: dict[str, int]


def extract_30m_demand(forecast: ForecastBatch | None) -> dict[str, float]:
    """Sum the 6 x 5-minute forecast steps into 30-minute zone demand D_z."""
    if forecast is None:
        return {zid: 0.0 for zid in ZONE_IDS}
    arr = forecast.to_numpy()[0]  # [6, 9]
    totals = arr.sum(axis=0)
    return {zid: float(max(0.0, totals[idx])) for idx, zid in enumerate(ZONE_IDS)}


def estimate_supply_and_demand(
    snapshot: FleetSnapshot,
    forecast: ForecastBatch | None,
    road_graph: RoadGraph,
    *,
    horizon_s: float = 1800.0,
    avg_service_time_s: float = 900.0,
    tick_duration_s: int = 1,
    assigned_vehicle_ids: set[str] | None = None,
    extra_reposition_targets: Mapping[str, str] | None = None,
    blocked_edges: set[str] | None = None,
    taxi_speed_mps: float = 13.89,
) -> SupplyDemandEstimate:
    """Compute aligned 30-minute D_z and C_z per zone.

    Each taxi is counted in at most ONE zone:
    - IDLE (not newly assigned): current zone, available immediately.
    - REPOSITIONING (existing or proposed): target zone ONLY, minus ETA to zone stop.
    - TO_PICKUP / OCCUPIED / newly assigned: current/expected zone, minus ETA until available.
    Idle taxi inventory is returned separately from service capacity C_z.
    """
    demand_30m = extract_30m_demand(forecast)
    capacity_30m: dict[str, float] = {zid: 0.0 for zid in ZONE_IDS}
    idle_taxis: dict[str, int] = {zid: 0 for zid in ZONE_IDS}
    repositioning_taxis: dict[str, int] = {zid: 0 for zid in ZONE_IDS}
    busy_taxis: dict[str, int] = {zid: 0 for zid in ZONE_IDS}

    assigned = assigned_vehicle_ids or set()
    extra_repos = extra_reposition_targets or {}
    service_time = max(1.0, float(avg_service_time_s))
    seen_vehicles: set[str] = set()

    for v in snapshot.vehicles:
        if v.role != VehicleRole.TAXI:
            continue
        if v.vehicle_id in seen_vehicles:
            continue
        seen_vehicles.add(v.vehicle_id)

        if v.vehicle_id in extra_repos:
            target_zone = extra_repos[v.vehicle_id]
            start_loc = RoadLocation(edge_id=v.edge_id, offset_m=v.offset_m)
            stop_loc = road_graph.zone_stop_location(target_zone)
            try:
                eta_s = road_graph.estimate_eta_s(
                    start_loc,
                    stop_loc,
                    speed_mps=taxi_speed_mps,
                    blocked_edges=blocked_edges,
                )
            except Exception:
                eta_s = horizon_s
            avail_window = max(0.0, horizon_s - eta_s)
            capacity_30m[target_zone] += avail_window / service_time
            repositioning_taxis[target_zone] += 1

        elif v.vehicle_id in assigned or v.status in (TaxiStatus.TO_PICKUP, TaxiStatus.OCCUPIED):
            if v.available_at_tick is not None:
                eta_s = max(0.0, float(v.available_at_tick - snapshot.tick) * tick_duration_s)
            else:
                eta_s = service_time * 0.5
            avail_window = max(0.0, horizon_s - eta_s)
            capacity_30m[v.zone_id] += avail_window / service_time
            busy_taxis[v.zone_id] += 1

        elif v.status == TaxiStatus.REPOSITIONING:
            target_zone = v.reposition_target_zone or v.zone_id
            if v.available_at_tick is not None:
                eta_s = max(0.0, float(v.available_at_tick - snapshot.tick) * tick_duration_s)
            else:
                start_loc = RoadLocation(edge_id=v.edge_id, offset_m=v.offset_m)
                stop_loc = road_graph.zone_stop_location(target_zone)
                try:
                    eta_s = road_graph.estimate_eta_s(
                        start_loc,
                        stop_loc,
                        speed_mps=taxi_speed_mps,
                        blocked_edges=blocked_edges,
                    )
                except Exception:
                    eta_s = horizon_s
            avail_window = max(0.0, horizon_s - eta_s)
            capacity_30m[target_zone] += avail_window / service_time
            repositioning_taxis[target_zone] += 1

        else:  # TaxiStatus.IDLE
            capacity_30m[v.zone_id] += horizon_s / service_time
            idle_taxis[v.zone_id] += 1

    return SupplyDemandEstimate(
        demand_30m=demand_30m,
        capacity_30m=capacity_30m,
        idle_taxis=idle_taxis,
        repositioning_taxis=repositioning_taxis,
        busy_taxis=busy_taxis,
    )
