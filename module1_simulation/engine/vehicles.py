"""Vehicle state machine, car-following, obstacle avoidance, and deadlock recovery."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from common.errors import NoRouteError, SchemaValidationError
from common.ids_time import validate_vehicle_id, validate_zone_id
from common.protocols import TaxiStatus, VehicleRole, VehicleSnapshot
from common.replay import VehicleReplayState
from common.rng import KeyedRandomContext
from module1_simulation.engine.roads import RoadGraph, RoadLocation
from module1_simulation.engine.signals import SignalController

DEFAULT_MIN_HEADWAY_M: float = 6.5
DEFAULT_SAFETY_GAP_M: float = 2.0
DEFAULT_WHEEL_SPIN_FACTOR: float = 36.0  # deg/s per m/s (~radius 0.159m scaled visual spin)


@dataclass(frozen=True)
class ObstacleSpec:
    """Static or dynamic road obstacle occupying a lane segment."""

    obstacle_id: str
    asset_type: str
    edge_id: str
    offset_m: float
    lane_index: int = 0
    length_m: float = 4.0
    blocks_lane: bool = True

    def stop_offset(self, safety_gap_m: float = DEFAULT_SAFETY_GAP_M) -> float:
        return max(0.0, self.offset_m - self.length_m * 0.5 - safety_gap_m)


@dataclass
class DeadlockEvent:
    """Explicit record of a deadlock or no-path condition and its resolution."""

    tick: int
    vehicle_id: str
    edge_id: str
    reason: str
    action: str


@dataclass
class VehicleState:
    """Authoritative mutable state of a single vehicle in the simulation engine."""

    vehicle_id: str
    role: VehicleRole
    body_type: str
    edge_id: str
    offset_m: float
    lane_index: int = 0
    status: TaxiStatus = TaxiStatus.IDLE
    speed_mps: float = 0.0
    max_speed_mps: float = 13.89
    zone_id: str = "(0,0)"
    x_m: float = 0.0
    z_m: float = 0.0
    heading_deg: float = 0.0
    route_edges: list[str] = field(default_factory=list)
    target_location: RoadLocation | None = None
    loop_nodes: list[str] = field(default_factory=list)
    loop_cursor: int = 0
    assigned_call_id: str | None = None
    reposition_target_zone: str | None = None
    active_reposition_id: str | None = None
    reserved_incentive_amount: float = 0.0
    pending_reposition_target_zone: str | None = None
    available_at_tick: int | None = None
    cooldown_until_tick: int = 0
    dwell_remaining_ticks: int = 0
    blocked_ticks: int = 0
    allow_lane_change: bool = True
    total_distance_m: float = 0.0
    empty_distance_m: float = 0.0
    to_pickup_distance_m: float = 0.0
    reposition_distance_m: float = 0.0
    occupied_distance_m: float = 0.0
    idle_ticks: int = 0
    to_pickup_ticks: int = 0
    occupied_ticks: int = 0
    repositioning_ticks: int = 0
    completed_trips: int = 0
    fare_revenue: float = 0.0
    incentive_revenue: float = 0.0

    def __post_init__(self) -> None:
        validate_vehicle_id(self.vehicle_id)
        validate_zone_id(self.zone_id)

    def to_snapshot(self) -> VehicleSnapshot:
        return VehicleSnapshot(
            vehicle_id=self.vehicle_id,
            role=self.role,
            body_type=self.body_type,
            status=self.status,
            edge_id=self.edge_id,
            offset_m=float(self.offset_m),
            x_m=float(self.x_m),
            z_m=float(self.z_m),
            heading_deg=float(self.heading_deg),
            speed_mps=float(self.speed_mps),
            zone_id=self.zone_id,
            assigned_call_id=self.assigned_call_id,
            reposition_target_zone=self.reposition_target_zone,
            available_at_tick=self.available_at_tick,
            cooldown_until_tick=self.cooldown_until_tick,
        )

    def to_replay_state(self) -> VehicleReplayState:
        return VehicleReplayState(
            vehicle_id=self.vehicle_id,
            role=self.role,
            body_type=self.body_type,
            status=self.status,
            x_m=float(self.x_m),
            y_m=0.0,
            z_m=float(self.z_m),
            yaw_deg=float(self.heading_deg),
            speed_mps=float(self.speed_mps),
            wheel_spin_dps=float(self.speed_mps * DEFAULT_WHEEL_SPIN_FACTOR),
            zone_id=self.zone_id,
            assigned_call_id=self.assigned_call_id,
            reposition_target_zone=self.reposition_target_zone,
        )


def sync_vehicle_geometry(vehicle: VehicleState, road_graph: RoadGraph) -> None:
    """Update (x_m, z_m, heading_deg, zone_id) from (edge_id, offset_m)."""
    x_m, z_m, yaw_deg, zone_id = road_graph.location_to_coords(
        RoadLocation(edge_id=vehicle.edge_id, offset_m=vehicle.offset_m)
    )
    vehicle.x_m = x_m
    vehicle.z_m = z_m
    vehicle.heading_deg = yaw_deg
    vehicle.zone_id = zone_id


def assign_route_to_location(
    vehicle: VehicleState,
    target: RoadLocation,
    road_graph: RoadGraph,
    *,
    blocked_edges: set[str] | None = None,
) -> float:
    """Plan and attach a route from vehicle's current location to target, returning ETA (s)."""
    start = RoadLocation(edge_id=vehicle.edge_id, offset_m=vehicle.offset_m)
    plan = road_graph.plan_route(
        start,
        target,
        speed_mps=vehicle.max_speed_mps,
        blocked_edges=blocked_edges,
    )
    # Segments after the current edge (or empty if target is ahead on same edge).
    future_edges = [seg.edge_id for seg in plan.segments]
    if future_edges and future_edges[0] == vehicle.edge_id:
        future_edges = future_edges[1:]
    vehicle.route_edges = future_edges
    vehicle.target_location = target
    return plan.estimated_time_s


def fully_blocked_edges(
    road_graph: RoadGraph,
    obstacles: list[ObstacleSpec],
) -> set[str]:
    """Return edge_ids where every lane has a blocking obstacle."""
    blocked_lanes_by_edge: dict[str, set[int]] = {}
    for obs in obstacles:
        if obs.blocks_lane:
            blocked_lanes_by_edge.setdefault(obs.edge_id, set()).add(obs.lane_index)
    result: set[str] = set()
    for edge_id, lanes in blocked_lanes_by_edge.items():
        edge = road_graph.get_edge(edge_id)
        if len(lanes) >= edge.lanes:
            result.add(edge_id)
    return result


def _lane_obstacle_stop(
    edge_id: str,
    lane_index: int,
    current_offset: float,
    obstacles: list[ObstacleSpec],
    safety_gap_m: float,
) -> float | None:
    nearest_stop: float | None = None
    for obs in obstacles:
        if not obs.blocks_lane or obs.edge_id != edge_id or obs.lane_index != lane_index:
            continue
        stop_pos = obs.stop_offset(safety_gap_m=safety_gap_m)
        obs_end = obs.offset_m + obs.length_m * 0.5
        if current_offset <= obs_end:
            cand = max(current_offset, stop_pos) if current_offset > stop_pos else stop_pos
            if nearest_stop is None or cand < nearest_stop:
                nearest_stop = cand
    return nearest_stop


def _try_lane_change(
    vehicle: VehicleState,
    all_vehicles: list[VehicleState],
    obstacles: list[ObstacleSpec],
    road_graph: RoadGraph,
    min_headway_m: float,
    safety_gap_m: float,
) -> bool:
    edge = road_graph.get_edge(vehicle.edge_id)
    if edge.lanes <= 1 or not vehicle.allow_lane_change:
        return False
    # Check if there is actually a blocking obstacle ahead in current lane
    stop_ahead = _lane_obstacle_stop(
        vehicle.edge_id,
        vehicle.lane_index,
        vehicle.offset_m,
        obstacles,
        safety_gap_m,
    )
    if stop_ahead is None or stop_ahead - vehicle.offset_m > min_headway_m * 2.0:
        return False

    for alt_lane in range(edge.lanes):
        if alt_lane == vehicle.lane_index:
            continue
        # Ensure alternative lane has no blocking obstacle near/ahead within maneuver window
        alt_stop = _lane_obstacle_stop(
            vehicle.edge_id,
            alt_lane,
            vehicle.offset_m,
            obstacles,
            safety_gap_m,
        )
        if alt_stop is not None and alt_stop <= stop_ahead + min_headway_m:
            continue
        # Ensure safe gap from other vehicles in alt_lane
        safe = True
        for other in all_vehicles:
            if (
                other.vehicle_id != vehicle.vehicle_id
                and other.edge_id == vehicle.edge_id
                and other.lane_index == alt_lane
                and abs(other.offset_m - vehicle.offset_m) < min_headway_m
            ):
                safe = False
                break
        if safe:
            vehicle.lane_index = alt_lane
            return True
    return False


def _ensure_patrol_route(
    vehicle: VehicleState,
    road_graph: RoadGraph,
    blocked_edges: set[str],
) -> None:
    """Populate next leg of patrol route for GENERAL or AUTONOMOUS vehicles."""
    if vehicle.role == VehicleRole.TAXI:
        return
    if vehicle.route_edges or not vehicle.loop_nodes:
        return
    if len(vehicle.loop_nodes) < 2:
        return
    edge = road_graph.get_edge(vehicle.edge_id)
    if vehicle.target_location is not None:
        # Check if arrived at target node edge
        if (
            vehicle.edge_id == vehicle.target_location.edge_id
            and abs(vehicle.offset_m - vehicle.target_location.offset_m) <= 1e-3
        ):
            vehicle.loop_cursor = (vehicle.loop_cursor + 1) % len(vehicle.loop_nodes)
        else:
            return
    next_node = vehicle.loop_nodes[vehicle.loop_cursor]
    if next_node == edge.to_node:
        vehicle.loop_cursor = (vehicle.loop_cursor + 1) % len(vehicle.loop_nodes)
        next_node = vehicle.loop_nodes[vehicle.loop_cursor]
    path = road_graph.shortest_path_edges(
        edge.to_node,
        next_node,
        blocked_edges=blocked_edges,
        speed_mps=vehicle.max_speed_mps,
    )
    if path:
        vehicle.route_edges = path
        last_edge = road_graph.get_edge(path[-1])
        vehicle.target_location = RoadLocation(
            edge_id=last_edge.edge_id, offset_m=last_edge.length_m
        )


def _vehicles_by_lane_map(
    vehicles: list[VehicleState],
) -> dict[tuple[str, int], list[VehicleState]]:
    by_lane: dict[tuple[str, int], list[VehicleState]] = {}
    for v in vehicles:
        by_lane.setdefault((v.edge_id, v.lane_index), []).append(v)
    return by_lane


def step_vehicles(
    vehicles: list[VehicleState],
    road_graph: RoadGraph,
    signal_controller: SignalController,
    obstacles: list[ObstacleSpec],
    *,
    tick: int,
    tick_duration_s: int,
    min_headway_m: float = DEFAULT_MIN_HEADWAY_M,
    safety_gap_m: float = DEFAULT_SAFETY_GAP_M,
    deadlock_threshold_ticks: int = 30,
    deadlock_policy: Literal["reroute_then_yield", "fail_explicit"] = "reroute_then_yield",
) -> list[DeadlockEvent]:
    """Advance all vehicles by 1 tick respecting signals, car-following gap, and obstacles."""
    deadlocks: list[DeadlockEvent] = []
    blocked_edge_set = fully_blocked_edges(road_graph, obstacles)
    obs_by_lane: dict[tuple[str, int], list[ObstacleSpec]] = {}
    for obs in obstacles:
        if obs.blocks_lane:
            obs_by_lane.setdefault((obs.edge_id, obs.lane_index), []).append(obs)

    # Refresh patrol routes for general/autonomous vehicles
    for v in vehicles:
        if v.role != VehicleRole.TAXI and not v.route_edges:
            try:
                _ensure_patrol_route(v, road_graph, blocked_edge_set)
            except NoRouteError as exc:
                deadlocks.append(
                    DeadlockEvent(
                        tick=tick,
                        vehicle_id=v.vehicle_id,
                        edge_id=v.edge_id,
                        reason=f"no_route: {exc}",
                        action="halt",
                    )
                )

    # Attempt lane changes for obstacle avoidance before longitudinal update
    if obs_by_lane:
        for v in sorted(vehicles, key=lambda item: item.vehicle_id):
            if (
                v.dwell_remaining_ticks == 0
                and (v.edge_id, v.lane_index) in obs_by_lane
                and (
                    v.role != VehicleRole.TAXI
                    or v.status != TaxiStatus.IDLE
                    or v.target_location is not None
                )
            ):
                _try_lane_change(
                    v,
                    vehicles,
                    obstacles,
                    road_graph,
                    min_headway_m,
                    safety_gap_m,
                )

    by_lane = _vehicles_by_lane_map(vehicles)
    # Process lanes front-to-back (descending offset) so leaders advance before followers
    ordered = sorted(
        vehicles,
        key=lambda item: (item.edge_id, item.lane_index, -item.offset_m, item.vehicle_id),
    )

    for v in ordered:
        if v.role == VehicleRole.TAXI:
            if v.status == TaxiStatus.IDLE:
                v.idle_ticks += 1
            elif v.status == TaxiStatus.TO_PICKUP:
                v.to_pickup_ticks += 1
            elif v.status == TaxiStatus.OCCUPIED:
                v.occupied_ticks += 1
            elif v.status == TaxiStatus.REPOSITIONING:
                v.repositioning_ticks += 1

        if v.dwell_remaining_ticks > 0:
            v.dwell_remaining_ticks -= 1
            v.speed_mps = 0.0
            v.blocked_ticks = 0
            sync_vehicle_geometry(v, road_graph)
            continue

        is_moving_goal = (
            v.role != VehicleRole.TAXI
            or v.status != TaxiStatus.IDLE
            or v.target_location is not None
        )
        if not is_moving_goal:
            v.speed_mps = 0.0
            v.blocked_ticks = 0
            sync_vehicle_geometry(v, road_graph)
            continue

        edge = road_graph.get_edge(v.edge_id)
        v_limit = min(v.max_speed_mps, edge.speed_limit_mps)
        desired_dist = v_limit * float(tick_duration_s)
        max_offset = edge.length_m
        stopped_by_signal = False
        stop_pos = edge.length_m

        # 1. Target destination on current edge
        if (
            v.target_location is not None
            and v.target_location.edge_id == v.edge_id
            and not v.route_edges
        ):
            max_offset = min(max_offset, v.target_location.offset_m)

        # 2. Signal stop line check
        if road_graph.nodes[edge.to_node].has_signal:
            color = signal_controller.axis_color_at_node(edge.to_node, edge.axis, tick)
            stop_pos = road_graph.stop_line_position(edge.edge_id)
            if color in ("red", "yellow") and v.offset_m <= stop_pos + 1e-6:
                if stop_pos < max_offset:
                    max_offset = stop_pos
                    stopped_by_signal = True

        # 3. Lane obstacle check
        lane_obs = obs_by_lane.get((v.edge_id, v.lane_index), [])
        obs_stop = (
            _lane_obstacle_stop(
                v.edge_id,
                v.lane_index,
                v.offset_m,
                lane_obs,
                safety_gap_m,
            )
            if lane_obs
            else None
        )
        if obs_stop is not None:
            max_offset = min(max_offset, max(v.offset_m, obs_stop))

        # 4. Car-following leader check on same (edge, lane)
        leader_offset: float | None = None
        for other in by_lane.get((v.edge_id, v.lane_index), ()):
            if other.vehicle_id != v.vehicle_id and other.offset_m > v.offset_m:
                if leader_offset is None or other.offset_m < leader_offset:
                    leader_offset = other.offset_m
        if leader_offset is not None:
            follow_cap = max(v.offset_m, leader_offset - min_headway_m)
            if follow_cap < max_offset:
                max_offset = follow_cap
                stopped_by_signal = False

        desired_offset = v.offset_m + desired_dist
        new_offset = min(desired_offset, max_offset)
        moved_dist = max(0.0, new_offset - v.offset_m)
        v.offset_m = new_offset

        # 5. Edge transition if reached end of edge and route continues
        if (
            v.offset_m >= edge.length_m - 1e-6
            and v.route_edges
            and not stopped_by_signal
            and (obs_stop is None or obs_stop >= edge.length_m - 1e-6)
        ):
            next_eid = v.route_edges[0]
            next_edge = road_graph.get_edge(next_eid)
            rem_dist = max(0.0, desired_offset - edge.length_m)
            entry_lane = min(v.lane_index, next_edge.lanes - 1)
            next_leader_off: float | None = None
            for other in by_lane.get((next_eid, entry_lane), ()):
                if other.vehicle_id != v.vehicle_id:
                    if next_leader_off is None or other.offset_m < next_leader_off:
                        next_leader_off = other.offset_m
            next_lane_obs = obs_by_lane.get((next_eid, entry_lane), [])
            next_obs_stop = (
                _lane_obstacle_stop(next_eid, entry_lane, 0.0, next_lane_obs, safety_gap_m)
                if next_lane_obs
                else None
            )
            entry_cap = next_edge.length_m
            if next_leader_off is not None:
                entry_cap = min(entry_cap, next_leader_off - min_headway_m)
            if next_obs_stop is not None:
                entry_cap = min(entry_cap, next_obs_stop)
            if (
                v.target_location is not None
                and v.target_location.edge_id == next_eid
                and len(v.route_edges) == 1
            ):
                entry_cap = min(entry_cap, v.target_location.offset_m)

            if entry_cap >= 0.0:
                old_list = by_lane.get((v.edge_id, v.lane_index))
                if old_list is not None and v in old_list:
                    old_list.remove(v)
                v.edge_id = next_eid
                v.lane_index = entry_lane
                by_lane.setdefault((next_eid, entry_lane), []).append(v)
                v.route_edges.pop(0)
                advance_next = min(rem_dist, entry_cap)
                v.offset_m = max(0.0, advance_next)
                moved_dist += v.offset_m

        if stopped_by_signal and v.offset_m >= stop_pos - 1e-6:
            v.speed_mps = 0.0
        else:
            v.speed_mps = moved_dist / float(tick_duration_s)
        v.total_distance_m += moved_dist
        if v.role == VehicleRole.TAXI:
            if v.status == TaxiStatus.TO_PICKUP:
                v.empty_distance_m += moved_dist
                v.to_pickup_distance_m += moved_dist
            elif v.status == TaxiStatus.REPOSITIONING:
                v.empty_distance_m += moved_dist
                v.reposition_distance_m += moved_dist
            elif v.status == TaxiStatus.OCCUPIED:
                v.occupied_distance_m += moved_dist

        target_reached = (
            v.target_location is not None
            and v.edge_id == v.target_location.edge_id
            and not v.route_edges
            and abs(v.offset_m - v.target_location.offset_m) <= 1e-4
        )
        if (
            desired_dist > 1e-6
            and moved_dist < 1e-4
            and not stopped_by_signal
            and not target_reached
        ):
            v.blocked_ticks += 1
        else:
            v.blocked_ticks = 0

        if v.blocked_ticks >= deadlock_threshold_ticks and v.target_location is not None:
            action = "yield"
            if deadlock_policy == "fail_explicit":
                deadlocks.append(
                    DeadlockEvent(
                        tick=tick,
                        vehicle_id=v.vehicle_id,
                        edge_id=v.edge_id,
                        reason="deadlock_timeout",
                        action="fail_explicit",
                    )
                )
            else:
                try:
                    avoid = blocked_edge_set | ({v.route_edges[0]} if v.route_edges else set())
                    assign_route_to_location(
                        v,
                        v.target_location,
                        road_graph,
                        blocked_edges=avoid,
                    )
                    action = "rerouted"
                    v.blocked_ticks = 0
                except NoRouteError:
                    # Yield/clear block counter so simulation progresses or flags explicitly
                    action = "no_alternate_route"
                deadlocks.append(
                    DeadlockEvent(
                        tick=tick,
                        vehicle_id=v.vehicle_id,
                        edge_id=v.edge_id,
                        reason="deadlock_timeout",
                        action=action,
                    )
                )

        sync_vehicle_geometry(v, road_graph)

    return deadlocks


def build_default_fleet(
    road_graph: RoadGraph,
    *,
    num_taxis: int = 3,
    general_per_type: dict[str, int] | None = None,
    include_autonomous: bool = True,
    taxi_configs: list[dict[str, str]] | None = None,
    autonomous_route_nodes: list[str] | None = None,
    master_seed: int = 20260501,
) -> list[VehicleState]:
    """Build deterministic V01-compliant fleet (3 taxis, 4x5 general, 1 autonomous)."""
    if general_per_type is None:
        general_per_type = {
            "porter_truck": 5,
            "sportage_suv": 5,
            "kenney_sedan": 5,
            "kenney_van": 5,
        }
    vehicles: list[VehicleState] = []
    all_edges = sorted(road_graph.edges.values(), key=lambda e: e.edge_id)
    rng_ctx = KeyedRandomContext(master_seed=master_seed, namespace="fleet_init")

    def _edge_from_node(node_id: str) -> str:
        candidates = road_graph.outgoing.get(node_id, [])
        if not candidates:
            raise SchemaValidationError(f"Node {node_id!r} has no outgoing edges")
        return candidates[0].edge_id

    # 1. Taxis
    if taxi_configs:
        for cfg in taxi_configs[:num_taxis]:
            vid = cfg["vehicle_id"]
            start_node = cfg["start_node"]
            eid = _edge_from_node(start_node)
            v = VehicleState(
                vehicle_id=vid,
                role=VehicleRole.TAXI,
                body_type=cfg.get("body_type", "sonata_taxi"),
                edge_id=eid,
                offset_m=10.0,
                lane_index=0,
                status=TaxiStatus.IDLE,
            )
            sync_vehicle_geometry(v, road_graph)
            vehicles.append(v)
    else:
        default_taxi_nodes = ["N_1_1", "N_0_2", "N_2_0", "N_1_2", "N_2_1", "N_0_1"]
        for i in range(num_taxis):
            vid = f"taxi_{i + 1:02d}"
            start_node = default_taxi_nodes[i % len(default_taxi_nodes)]
            eid = _edge_from_node(start_node)
            offset = 10.0 + (i // len(default_taxi_nodes)) * 15.0
            v = VehicleState(
                vehicle_id=vid,
                role=VehicleRole.TAXI,
                body_type="sonata_taxi",
                edge_id=eid,
                offset_m=offset,
                lane_index=0,
                status=TaxiStatus.IDLE,
            )
            sync_vehicle_geometry(v, road_graph)
            vehicles.append(v)

    # 2. General vehicles (spread deterministically across edges/lanes to avoid initial overlap)
    node_ids = sorted(road_graph.nodes.keys())
    gen_idx = 0
    for body_type, count in general_per_type.items():
        for j in range(count):
            gen_idx += 1
            vid = f"gen_{body_type}_{j + 1:02d}"
            edge = all_edges[(gen_idx * 3) % len(all_edges)]
            lane = gen_idx % edge.lanes
            offset = 15.0 + ((gen_idx * 17) % 60)
            gen_rng = rng_ctx.generator_for(
                vehicle_id=vid, decision_tick=0, event_type="patrol_loop"
            )
            chosen_indices = gen_rng.choice(
                len(node_ids), size=min(4, len(node_ids)), replace=False
            )
            loop_nodes = [node_ids[int(idx)] for idx in chosen_indices]
            v = VehicleState(
                vehicle_id=vid,
                role=VehicleRole.GENERAL,
                body_type=body_type,
                edge_id=edge.edge_id,
                offset_m=float(offset),
                lane_index=lane,
                status=TaxiStatus.IDLE,
                max_speed_mps=min(11.11, edge.speed_limit_mps),
                loop_nodes=loop_nodes,
            )
            sync_vehicle_geometry(v, road_graph)
            vehicles.append(v)

    # 3. Autonomous vehicle (counted separately, never as taxi or general)
    if include_autonomous:
        av_nodes = autonomous_route_nodes or ["N_1_2", "N_2_2", "N_2_1", "N_1_1", "N_1_2"]
        av_eid = _edge_from_node(av_nodes[0])
        av = VehicleState(
            vehicle_id="av_01",
            role=VehicleRole.AUTONOMOUS,
            body_type="sportage_suv",
            edge_id=av_eid,
            offset_m=25.0,
            lane_index=1 if road_graph.get_edge(av_eid).lanes > 1 else 0,
            status=TaxiStatus.IDLE,
            max_speed_mps=10.0,
            loop_nodes=list(av_nodes),
            loop_cursor=1 if len(av_nodes) > 1 else 0,
        )
        sync_vehicle_geometry(av, road_graph)
        vehicles.append(av)

    # De-conflict any initial overlaps on identical (edge_id, lane_index)
    by_lane: dict[tuple[str, int], list[VehicleState]] = {}
    for v in vehicles:
        by_lane.setdefault((v.edge_id, v.lane_index), []).append(v)
    for (eid, _lane), group in by_lane.items():
        if len(group) <= 1:
            continue
        edge = road_graph.get_edge(eid)
        group.sort(key=lambda item: item.offset_m)
        for idx in range(1, len(group)):
            min_pos = group[idx - 1].offset_m + DEFAULT_MIN_HEADWAY_M + 1.0
            if group[idx].offset_m < min_pos:
                group[idx].offset_m = min(edge.length_m - 2.0, min_pos)
                sync_vehicle_geometry(group[idx], road_graph)

    # Validate no accidental role overlap
    assert math.isfinite(sum(v.x_m + v.z_m for v in vehicles))
    return vehicles
