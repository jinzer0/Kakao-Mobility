"""Minimum-cost idle taxi repositioning balancing shortage reduction vs empty-travel cost."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from common.errors import NoRouteError
from common.protocols import FleetSnapshot, TaxiStatus, VehicleRole, VehicleSnapshot
from common.spatial import ZONE_IDS
from module1_simulation.engine.roads import RoadGraph, RoadLocation
from module4_dispatch.imbalance import compute_zone_pressure


@dataclass(frozen=True)
class RepositionCandidate:
    """Candidate idle-taxi repositioning assignment before driver acceptance."""

    vehicle_id: str
    target_zone_id: str
    eta_s: float
    distance_m: float
    pressure_before: float
    shortage_reduction: float
    net_benefit: float


def plan_repositions(
    snapshot: FleetSnapshot,
    road_graph: RoadGraph,
    demand_30m: Mapping[str, float],
    capacity_30m: Mapping[str, float],
    *,
    exclude_vehicle_ids: set[str] | None = None,
    horizon_s: float = 1800.0,
    avg_service_time_s: float = 900.0,
    shortage_weight: float = 1.0,
    travel_cost_per_s: float = 0.02,
    max_distance_m: float = 400.0,
    max_vehicles: int = 2,
    min_pressure_threshold: float = 0.1,
    smoothing_c: float = 1.0,
    blocked_edges: set[str] | None = None,
    taxi_speed_mps: float = 13.89,
) -> list[RepositionCandidate]:
    """Solve minimum-cost assignment of idle taxis to deficit zones.

    - Strictly excludes busy, already-repositioning, cooldown-active, or call-assigned taxis.
    - Expands deficit zones into marginal capacity slots so multiple taxis do not pile
      into a zone whose deficit is already covered by one taxi.
    """
    if max_vehicles <= 0:
        return []

    excluded = exclude_vehicle_ids or set()
    eligible_taxis: list[VehicleSnapshot] = sorted(
        [
            v
            for v in snapshot.vehicles
            if v.role == VehicleRole.TAXI
            and v.status == TaxiStatus.IDLE
            and v.assigned_call_id is None
            and v.vehicle_id not in excluded
            and snapshot.tick >= v.cooldown_until_tick
        ],
        key=lambda v: v.vehicle_id,
    )
    if not eligible_taxis:
        return []

    pressures = compute_zone_pressure(demand_30m, capacity_30m, smoothing_c=smoothing_c)
    service_time = max(1.0, float(avg_service_time_s))
    max_cap_per_taxi = horizon_s / service_time

    # Build deficit slots (target_zone_id, slot_idx, residual_shortage)
    slots: list[tuple[str, int, float]] = []
    for zid in ZONE_IDS:
        p_z = pressures[zid]
        d_z = max(0.0, float(demand_30m.get(zid, 0.0)))
        c_z = max(0.0, float(capacity_30m.get(zid, 0.0)))
        deficit = max(0.0, d_z - c_z)
        if p_z < min_pressure_threshold or deficit <= 1e-6:
            continue
        max_slots = min(
            len(eligible_taxis), max(1, int(math.ceil(deficit / max(max_cap_per_taxi, 1e-6))))
        )
        for s_idx in range(max_slots):
            rem_deficit = max(0.0, deficit - s_idx * max_cap_per_taxi)
            if rem_deficit <= 1e-6:
                break
            slots.append((zid, s_idx, rem_deficit))

    if not slots:
        return []

    n_taxis = len(eligible_taxis)
    n_slots = len(slots)
    # Pad cost matrix with dummy "stay idle" columns (cost 0.0) so partial assignment is allowed
    total_cols = n_slots + n_taxis
    large_infeasible = 1e6
    cost_matrix = np.full((n_taxis, total_cols), large_infeasible, dtype=np.float64)
    meta: dict[tuple[int, int], RepositionCandidate] = {}

    for i, taxi in enumerate(eligible_taxis):
        # Staying idle column has 0 cost
        cost_matrix[i, n_slots + i] = 0.0
        start_loc = RoadLocation(edge_id=taxi.edge_id, offset_m=taxi.offset_m)
        for j, (target_zid, _slot_idx, rem_deficit) in enumerate(slots):
            if target_zid == taxi.zone_id:
                continue
            stop_loc = road_graph.zone_stop_location(target_zid)
            try:
                plan = road_graph.plan_route(
                    start_loc,
                    stop_loc,
                    speed_mps=taxi_speed_mps,
                    blocked_edges=blocked_edges,
                )
            except NoRouteError:
                continue
            if plan.total_distance_m > max_distance_m:
                continue
            eta_s = plan.estimated_time_s
            cap_gain = max(0.0, horizon_s - eta_s) / service_time
            shortage_red = min(rem_deficit, cap_gain)
            net_benefit = shortage_weight * shortage_red - travel_cost_per_s * eta_s
            if net_benefit <= 0.0:
                continue
            # Min-cost objective = -net_benefit (plus tiny deterministic tie-break)
            tie = 1e-9 * (i * 100 + j)
            cost_matrix[i, j] = -net_benefit + tie
            meta[(i, j)] = RepositionCandidate(
                vehicle_id=taxi.vehicle_id,
                target_zone_id=target_zid,
                eta_s=float(eta_s),
                distance_m=float(plan.total_distance_m),
                pressure_before=float(pressures[target_zid]),
                shortage_reduction=float(shortage_red),
                net_benefit=float(net_benefit),
            )

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    selected: list[RepositionCandidate] = []
    for r, c in zip(row_ind, col_ind, strict=True):
        if c < n_slots and (int(r), int(c)) in meta:
            selected.append(meta[(int(r), int(c))])

    selected.sort(
        key=lambda item: (
            -item.net_benefit,
            -item.pressure_before,
            item.vehicle_id,
            item.target_zone_id,
        )
    )
    return selected[:max_vehicles]
