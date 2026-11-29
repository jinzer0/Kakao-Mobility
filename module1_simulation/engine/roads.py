"""Directed road graph, coordinate projection, stop lines, and shortest-path routing."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Literal

from common.errors import NoRouteError, OutOfCityError, SchemaValidationError
from common.spatial import CityConfig, RoadEdge, RoadNode, SpatialTransformer, ZoneStop


@dataclass(frozen=True)
class RoadLocation:
    """Position along a directed road edge."""

    edge_id: str
    offset_m: float


@dataclass(frozen=True)
class RouteSegment:
    """Directed travel segment along a single road edge."""

    edge_id: str
    start_offset_m: float
    end_offset_m: float
    distance_m: float


@dataclass(frozen=True)
class RoutePlan:
    """Multi-segment directed route between two RoadLocations."""

    segments: tuple[RouteSegment, ...]
    total_distance_m: float
    estimated_time_s: float

    @property
    def edge_ids(self) -> tuple[str, ...]:
        return tuple(seg.edge_id for seg in self.segments)


class RoadGraph:
    """Directed road network derived strictly from CityConfig."""

    def __init__(self, city_config: CityConfig) -> None:
        self.city_config = city_config
        self.spatial = SpatialTransformer(city_config)
        self.nodes: dict[str, RoadNode] = {n.node_id: n for n in city_config.road_network.nodes}
        self.edges: dict[str, RoadEdge] = {e.edge_id: e for e in city_config.road_network.edges}
        self.outgoing: dict[str, list[RoadEdge]] = {nid: [] for nid in self.nodes}
        for edge in sorted(city_config.road_network.edges, key=lambda e: e.edge_id):
            self.outgoing[edge.from_node].append(edge)
        self.stops_by_zone: dict[str, ZoneStop] = {
            st.zone_id: st for st in city_config.road_network.stops
        }

    def get_edge(self, edge_id: str) -> RoadEdge:
        if edge_id not in self.edges:
            raise SchemaValidationError(f"Unknown edge_id: {edge_id!r}")
        return self.edges[edge_id]

    def get_node(self, node_id: str) -> RoadNode:
        if node_id not in self.nodes:
            raise SchemaValidationError(f"Unknown node_id: {node_id!r}")
        return self.nodes[node_id]

    def stop_line_position(self, edge_id: str) -> float:
        """Return the stop line offset along edge_id measured from from_node (in meters)."""
        edge = self.get_edge(edge_id)
        return max(0.0, edge.length_m - edge.stop_line_offset_m)

    def zone_stop_location(self, zone_id: str) -> RoadLocation:
        """Return the canonical ZoneStop RoadLocation for a 3x3 zone_id."""
        if zone_id not in self.stops_by_zone:
            raise SchemaValidationError(f"Unknown zone_id for stop lookup: {zone_id!r}")
        st = self.stops_by_zone[zone_id]
        return RoadLocation(edge_id=st.edge_id, offset_m=st.offset_m)

    def location_to_coords(self, loc: RoadLocation) -> tuple[float, float, float, str]:
        """Convert RoadLocation to (x_m, z_m, yaw_deg, zone_id)."""
        edge = self.get_edge(loc.edge_id)
        n_from = self.nodes[edge.from_node]
        n_to = self.nodes[edge.to_node]
        clamped_offset = max(0.0, min(edge.length_m, loc.offset_m))
        frac = clamped_offset / edge.length_m
        x_m = n_from.x_m + frac * (n_to.x_m - n_from.x_m)
        z_m = n_from.z_m + frac * (n_to.z_m - n_from.z_m)
        dx = n_to.x_m - n_from.x_m
        dz = n_to.z_m - n_from.z_m
        yaw_deg = math.degrees(math.atan2(dx, dz)) % 360.0
        zone_id = self.spatial.unity_to_zone_id(x_m, z_m)
        return x_m, z_m, yaw_deg, zone_id

    def coords_to_location(
        self,
        x_m: float,
        z_m: float,
        *,
        preferred_zone_id: str | None = None,
    ) -> RoadLocation:
        """Project in-city Unity (x_m, z_m) coordinates onto the nearest directed RoadEdge."""
        if not self.spatial.is_in_city(x_m, z_m):
            raise OutOfCityError(f"Coordinate ({x_m}, {z_m}) is outside city bounds")
        target_zone = preferred_zone_id or self.spatial.unity_to_zone_id(x_m, z_m)

        best_key: tuple[float, int, str] | None = None
        best_loc: RoadLocation | None = None
        for edge in self.edges.values():
            n_from = self.nodes[edge.from_node]
            n_to = self.nodes[edge.to_node]
            vx = n_to.x_m - n_from.x_m
            vz = n_to.z_m - n_from.z_m
            seg_len_sq = vx * vx + vz * vz
            if seg_len_sq <= 0.0:
                continue
            wx = x_m - n_from.x_m
            wz = z_m - n_from.z_m
            t = max(0.0, min(1.0, (wx * vx + wz * vz) / seg_len_sq))
            proj_x = n_from.x_m + t * vx
            proj_z = n_from.z_m + t * vz
            dist_sq = (x_m - proj_x) ** 2 + (z_m - proj_z) ** 2
            offset_m = t * edge.length_m
            zone_penalty = 0 if target_zone in edge.zone_ids else 1
            cand_key = (round(dist_sq, 9), zone_penalty, edge.edge_id)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_loc = RoadLocation(edge_id=edge.edge_id, offset_m=offset_m)

        if best_loc is None:
            raise NoRouteError("Road network has no traversable edges")
        return best_loc

    def shortest_path_edges(
        self,
        from_node: str,
        to_node: str,
        *,
        blocked_edges: set[str] | None = None,
        speed_mps: float | None = None,
        weight_mode: Literal["time", "distance"] = "time",
    ) -> list[str]:
        """Compute deterministic shortest directed path of edge_ids from from_node to to_node."""
        self.get_node(from_node)
        self.get_node(to_node)
        if from_node == to_node:
            return []

        blocked = blocked_edges or set()
        # Priority queue stores (cost, hop_count, edge_path_tuple, current_node)
        pq: list[tuple[float, int, tuple[str, ...], str]] = [(0.0, 0, (), from_node)]
        best_cost: dict[str, tuple[float, int, tuple[str, ...]]] = {from_node: (0.0, 0, ())}

        while pq:
            cost, hops, path, node = heapq.heappop(pq)
            if node == to_node:
                return list(path)
            recorded = best_cost.get(node)
            if recorded is not None and (cost, hops, path) > recorded:
                continue

            for edge in self.outgoing[node]:
                if edge.edge_id in blocked:
                    continue
                if weight_mode == "distance":
                    step_cost = edge.length_m
                else:
                    eff_speed = (
                        min(edge.speed_limit_mps, speed_mps)
                        if speed_mps is not None and speed_mps > 0.0
                        else edge.speed_limit_mps
                    )
                    step_cost = edge.length_m / eff_speed
                new_cost = round(cost + step_cost, 9)
                new_hops = hops + 1
                new_path = path + (edge.edge_id,)
                cand = (new_cost, new_hops, new_path)
                prev = best_cost.get(edge.to_node)
                if prev is None or cand < prev:
                    best_cost[edge.to_node] = cand
                    heapq.heappush(pq, (new_cost, new_hops, new_path, edge.to_node))

        raise NoRouteError(f"No directed road path from {from_node!r} to {to_node!r}")

    def plan_route(
        self,
        start: RoadLocation,
        end: RoadLocation,
        *,
        speed_mps: float | None = None,
        blocked_edges: set[str] | None = None,
    ) -> RoutePlan:
        """Build a directed RoutePlan from start RoadLocation to end RoadLocation."""
        start_edge = self.get_edge(start.edge_id)
        end_edge = self.get_edge(end.edge_id)
        blocked = blocked_edges or set()

        if end.edge_id in blocked:
            raise NoRouteError(f"Destination edge {end.edge_id!r} is completely blocked")

        def _seg_time(edge: RoadEdge, dist_m: float) -> float:
            eff_speed = (
                min(edge.speed_limit_mps, speed_mps)
                if speed_mps is not None and speed_mps > 0.0
                else edge.speed_limit_mps
            )
            return dist_m / eff_speed

        start_off = max(0.0, min(start_edge.length_m, start.offset_m))
        end_off = max(0.0, min(end_edge.length_m, end.offset_m))

        if start.edge_id == end.edge_id and end_off >= start_off - 1e-9:
            if start.edge_id in blocked and end_off > start_off + 1e-9:
                raise NoRouteError(f"Edge {start.edge_id!r} is blocked")
            dist = max(0.0, end_off - start_off)
            seg = RouteSegment(
                edge_id=start.edge_id,
                start_offset_m=start_off,
                end_offset_m=end_off,
                distance_m=dist,
            )
            return RoutePlan(
                segments=(seg,) if dist > 0.0 or start_off == end_off else (),
                total_distance_m=dist,
                estimated_time_s=_seg_time(start_edge, dist),
            )

        segments: list[RouteSegment] = []
        total_dist = 0.0
        total_time = 0.0

        rem_start = max(0.0, start_edge.length_m - start_off)
        if start.edge_id in blocked and rem_start > 1e-9:
            raise NoRouteError(f"Start edge {start.edge_id!r} is blocked ahead")
        if rem_start > 1e-9:
            segments.append(
                RouteSegment(
                    edge_id=start.edge_id,
                    start_offset_m=start_off,
                    end_offset_m=start_edge.length_m,
                    distance_m=rem_start,
                )
            )
            total_dist += rem_start
            total_time += _seg_time(start_edge, rem_start)

        mid_edge_ids = self.shortest_path_edges(
            start_edge.to_node,
            end_edge.from_node,
            blocked_edges=blocked,
            speed_mps=speed_mps,
            weight_mode="time",
        )
        for eid in mid_edge_ids:
            edge = self.edges[eid]
            segments.append(
                RouteSegment(
                    edge_id=eid,
                    start_offset_m=0.0,
                    end_offset_m=edge.length_m,
                    distance_m=edge.length_m,
                )
            )
            total_dist += edge.length_m
            total_time += _seg_time(edge, edge.length_m)

        if end_off > 1e-9 or not segments:
            segments.append(
                RouteSegment(
                    edge_id=end.edge_id,
                    start_offset_m=0.0,
                    end_offset_m=end_off,
                    distance_m=end_off,
                )
            )
            total_dist += end_off
            total_time += _seg_time(end_edge, end_off)

        return RoutePlan(
            segments=tuple(segments),
            total_distance_m=total_dist,
            estimated_time_s=total_time,
        )

    def estimate_eta_s(
        self,
        start: RoadLocation,
        end: RoadLocation,
        *,
        speed_mps: float | None = None,
        blocked_edges: set[str] | None = None,
        signal_delay_per_intersection_s: float = 0.0,
    ) -> float:
        """Estimate road travel time in seconds from start to end."""
        plan = self.plan_route(
            start,
            end,
            speed_mps=speed_mps,
            blocked_edges=blocked_edges,
        )
        signal_count = 0
        for seg in plan.segments[:-1]:
            to_node = self.edges[seg.edge_id].to_node
            if self.nodes[to_node].has_signal:
                signal_count += 1
        return plan.estimated_time_s + signal_count * signal_delay_per_intersection_s
