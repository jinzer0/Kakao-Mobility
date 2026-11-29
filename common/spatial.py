"""Frozen spatial contract: 3x3 city grid, road graph config, coordinate transform, and Geohash."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import pygeohash as pgh
from pydantic import BaseModel, ConfigDict, Field, model_validator

from common.errors import DuplicateIdError, OutOfCityError, SchemaValidationError
from common.ids_time import format_zone_id, parse_zone_id
from common.storage import read_yaml, sha256_canonical_json

ZONE_IDS: tuple[str, ...] = tuple(format_zone_id(r, c) for r in range(3) for c in range(3))
ZONE_INDEX: dict[str, int] = {z: idx for idx, z in enumerate(ZONE_IDS)}


class AxisConvention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: Literal["east_positive_meters"]
    z: Literal["north_positive_meters"]
    y: Literal["up_positive_meters"]


class GridConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: int = Field(ge=3, le=3)
    cols: int = Field(ge=3, le=3)
    block_size_m: float = Field(gt=0.0)
    origin_x_m: float
    origin_z_m: float
    axis_convention: AxisConvention
    boundary_rule: Literal["half_open_except_upper_max"]
    zone_order: list[str]

    @model_validator(mode="after")
    def _check_zone_order(self) -> GridConfig:
        if tuple(self.zone_order) != ZONE_IDS:
            raise SchemaValidationError(
                f"zone_order must equal canonical {list(ZONE_IDS)}, got {self.zone_order}"
            )
        return self

    @property
    def max_x_m(self) -> float:
        return self.origin_x_m + self.cols * self.block_size_m

    @property
    def max_z_m(self) -> float:
        return self.origin_z_m + self.rows * self.block_size_m


class CoordinateTransformConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin_lat: float = Field(ge=-90.0, le=90.0)
    origin_lon: float = Field(ge=-180.0, le=180.0)
    meters_per_deg_lat: float = Field(gt=0.0)
    meters_per_deg_lon: float = Field(gt=0.0)
    roundtrip_tolerance_m: float = Field(gt=0.0)
    geohash_precision: int = Field(ge=5, le=10)


class UnityMapConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prefab_path: str
    prefab_guid: str
    prefab_offset_m: tuple[float, float, float]
    unit_scale_m: float = Field(gt=0.0)


class SimulationClockConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tick_duration_s: int = Field(gt=0)
    forecast_step_s: int = Field(gt=0)
    forecast_horizon_steps: int = Field(ge=6, le=6)
    history_window_steps: int = Field(ge=24, le=24)


class RoadNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_id: str
    row: int = Field(ge=0, le=3)
    col: int = Field(ge=0, le=3)
    x_m: float
    z_m: float
    has_signal: bool


class RoadEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    edge_id: str
    from_node: str
    to_node: str
    direction: Literal["N", "S", "E", "W"]
    axis: Literal["NS", "EW"]
    length_m: float = Field(gt=0.0)
    lanes: int = Field(ge=1)
    speed_limit_mps: float = Field(gt=0.0)
    stop_line_offset_m: float = Field(ge=0.0)
    zone_ids: list[str] = Field(min_length=1)


class TrafficSignalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    signal_id: str
    node_id: str
    cycle_s: int = Field(gt=0)
    ew_green_s: int = Field(gt=0)
    ew_yellow_s: int = Field(gt=0)
    ns_green_s: int = Field(gt=0)
    ns_yellow_s: int = Field(gt=0)
    offset_s: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_cycle_sum(self) -> TrafficSignalConfig:
        total = self.ew_green_s + self.ew_yellow_s + self.ns_green_s + self.ns_yellow_s
        if total != self.cycle_s:
            raise SchemaValidationError(
                f"Signal {self.signal_id} phases sum to {total}s != cycle_s={self.cycle_s}s"
            )
        return self


class ZoneStop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stop_id: str
    zone_id: str
    edge_id: str
    offset_m: float = Field(ge=0.0)
    x_m: float
    z_m: float


class RoadNetworkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nodes: list[RoadNode]
    edges: list[RoadEdge]
    signals: list[TrafficSignalConfig]
    stops: list[ZoneStop]

    @model_validator(mode="after")
    def _check_referential_integrity(self) -> RoadNetworkConfig:
        node_ids = [n.node_id for n in self.nodes]
        if len(set(node_ids)) != len(node_ids):
            raise DuplicateIdError("Duplicate node_id in road_network.nodes")
        node_set = set(node_ids)

        edge_ids = [e.edge_id for e in self.edges]
        if len(set(edge_ids)) != len(edge_ids):
            raise DuplicateIdError("Duplicate edge_id in road_network.edges")
        edge_map = {e.edge_id: e for e in self.edges}

        for edge in self.edges:
            if edge.from_node not in node_set or edge.to_node not in node_set:
                raise SchemaValidationError(
                    f"Edge {edge.edge_id} references unknown node "
                    f"({edge.from_node}->{edge.to_node})"
                )
            for z in edge.zone_ids:
                parse_zone_id(z)

        signal_ids = [s.signal_id for s in self.signals]
        if len(set(signal_ids)) != len(signal_ids):
            raise DuplicateIdError("Duplicate signal_id in road_network.signals")
        for sig in self.signals:
            if sig.node_id not in node_set:
                raise SchemaValidationError(
                    f"Signal {sig.signal_id} references unknown node {sig.node_id}"
                )

        stop_zones = [st.zone_id for st in self.stops]
        if set(stop_zones) != set(ZONE_IDS) or len(stop_zones) != len(ZONE_IDS):
            raise SchemaValidationError("road_network.stops must have exactly 1 stop per zone")
        for st in self.stops:
            if st.edge_id not in edge_map:
                raise SchemaValidationError(
                    f"Stop {st.stop_id} references unknown edge {st.edge_id}"
                )
        return self


class CityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    city_name: str
    timezone: Literal["Asia/Seoul"]
    grid: GridConfig
    coordinate_transform: CoordinateTransformConfig
    unity_map: UnityMapConfig
    simulation_clock: SimulationClockConfig
    road_network: RoadNetworkConfig


def load_city_config(path: Path | str = "configs/city.yaml") -> CityConfig:
    """Load and validate configs/city.yaml."""
    raw = read_yaml(path)
    return CityConfig.model_validate(raw)


def compute_city_config_hash(config: CityConfig) -> str:
    """Compute canonical SHA-256 hash of a validated CityConfig."""
    return sha256_canonical_json(config.model_dump(mode="json"))


class SpatialTransformer:
    """Deterministic Unity (x, z) <-> virtual (lat, lon) <-> 3x3 zone & Geohash mapper."""

    def __init__(self, config: CityConfig) -> None:
        self.config = config
        self._grid = config.grid
        self._tf = config.coordinate_transform
        self._geohash_index: dict[str, tuple[str, ...]] | None = None

    def unity_to_latlon(self, x_m: float, z_m: float) -> tuple[float, float]:
        """Convert Unity (x_m, z_m) in meters to virtual (lat, lon) in degrees."""
        if not (math.isfinite(x_m) and math.isfinite(z_m)):
            raise SchemaValidationError(f"Non-finite Unity coordinates: ({x_m}, {z_m})")
        lat = self._tf.origin_lat + (z_m - self._grid.origin_z_m) / self._tf.meters_per_deg_lat
        lon = self._tf.origin_lon + (x_m - self._grid.origin_x_m) / self._tf.meters_per_deg_lon
        return lat, lon

    def latlon_to_unity(self, lat: float, lon: float) -> tuple[float, float]:
        """Convert virtual (lat, lon) in degrees to Unity (x_m, z_m) in meters."""
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise SchemaValidationError(f"Non-finite lat/lon coordinates: ({lat}, {lon})")
        x_m = self._grid.origin_x_m + (lon - self._tf.origin_lon) * self._tf.meters_per_deg_lon
        z_m = self._grid.origin_z_m + (lat - self._tf.origin_lat) * self._tf.meters_per_deg_lat
        return x_m, z_m

    _BOUNDARY_EPS_M: float = 1e-6

    def is_in_city(self, x_m: float, z_m: float) -> bool:
        """Check whether Unity (x_m, z_m) lies within [origin - eps, max + eps]."""
        if not (math.isfinite(x_m) and math.isfinite(z_m)):
            return False
        eps = min(self._BOUNDARY_EPS_M, self._tf.roundtrip_tolerance_m * 0.1)
        return (
            (self._grid.origin_x_m - eps) <= x_m <= (self._grid.max_x_m + eps)
            and (self._grid.origin_z_m - eps) <= z_m <= (self._grid.max_z_m + eps)
        )

    def unity_to_zone_id(self, x_m: float, z_m: float) -> str:
        """Map Unity (x_m, z_m) to '(row,col)' using [min, max) except upper edge inclusive.

        Clamps float64 roundtrip drift within boundary epsilon; raises OutOfCityError outside.
        """
        if not self.is_in_city(x_m, z_m):
            raise OutOfCityError(
                f"Coordinate ({x_m}, {z_m}) is outside city bounds "
                f"x=[{self._grid.origin_x_m}, {self._grid.max_x_m}], "
                f"z=[{self._grid.origin_z_m}, {self._grid.max_z_m}]"
            )
        clamped_x = min(max(x_m, self._grid.origin_x_m), self._grid.max_x_m)
        clamped_z = min(max(z_m, self._grid.origin_z_m), self._grid.max_z_m)
        col = int(math.floor((clamped_x - self._grid.origin_x_m) / self._grid.block_size_m))
        row = int(math.floor((clamped_z - self._grid.origin_z_m) / self._grid.block_size_m))
        if col == self._grid.cols:
            col = self._grid.cols - 1
        if row == self._grid.rows:
            row = self._grid.rows - 1
        return format_zone_id(row, col)

    def latlon_to_zone_id(self, lat: float, lon: float) -> str:
        """Map virtual (lat, lon) to exact 3x3 zone_id, raising OutOfCityError if outside."""
        x_m, z_m = self.latlon_to_unity(lat, lon)
        return self.unity_to_zone_id(x_m, z_m)

    def encode_geohash(self, lat: float, lon: float) -> str:
        """Encode (lat, lon) to a Geohash string using configured precision."""
        return str(pgh.encode(lat, lon, precision=self._tf.geohash_precision))

    def build_geohash_zone_index(self, sample_step_m: float = 5.0) -> dict[str, tuple[str, ...]]:
        """Build a Geohash -> candidate 3x3 zone_ids index across the entire city."""
        buckets: dict[str, set[str]] = {}
        x_steps = int(math.ceil((self._grid.max_x_m - self._grid.origin_x_m) / sample_step_m))
        z_steps = int(math.ceil((self._grid.max_z_m - self._grid.origin_z_m) / sample_step_m))
        for ix in range(x_steps + 1):
            x_m = min(self._grid.origin_x_m + ix * sample_step_m, self._grid.max_x_m)
            for iz in range(z_steps + 1):
                z_m = min(self._grid.origin_z_m + iz * sample_step_m, self._grid.max_z_m)
                lat, lon = self.unity_to_latlon(x_m, z_m)
                gh = self.encode_geohash(lat, lon)
                zid = self.unity_to_zone_id(x_m, z_m)
                buckets.setdefault(gh, set()).add(zid)
        index = {
            gh: tuple(sorted(zids, key=lambda z: ZONE_INDEX[z]))
            for gh, zids in sorted(buckets.items())
        }
        self._geohash_index = index
        return index

    @property
    def geohash_zone_index(self) -> dict[str, tuple[str, ...]]:
        if self._geohash_index is None:
            return self.build_geohash_zone_index()
        return self._geohash_index

    def latlon_to_zone_via_geohash(
        self, lat: float, lon: float
    ) -> tuple[str, str, tuple[str, ...]]:
        """Lookup candidate zones by Geohash, then confirm exact zone via rectangular grid bounds.

        Returns (geohash, exact_zone_id, candidate_zones).
        """
        gh = self.encode_geohash(lat, lon)
        candidates = self.geohash_zone_index.get(gh, ())
        exact_zone = self.latlon_to_zone_id(lat, lon)
        if candidates and exact_zone not in candidates:
            # Fine-boundary safety: exact rectangular check is authoritative.
            candidates = tuple(sorted(set(candidates) | {exact_zone}, key=lambda z: ZONE_INDEX[z]))
        return gh, exact_zone, candidates

    @staticmethod
    def zone_neighbors(zone_id: str) -> tuple[str, ...]:
        """Return 4-connected Manhattan neighbor zone_ids in canonical order."""
        row, col = parse_zone_id(zone_id)
        neighbors: list[str] = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr <= 2 and 0 <= nc <= 2:
                neighbors.append(format_zone_id(nr, nc))
        return tuple(sorted(neighbors, key=lambda z: ZONE_INDEX[z]))
