"""Python traffic simulation engine package (single source of truth)."""

from module1_simulation.engine.passengers import PassengerState
from module1_simulation.engine.replay import ReplayRecorder
from module1_simulation.engine.roads import RoadGraph, RoadLocation, RoutePlan, RouteSegment
from module1_simulation.engine.signals import SignalColor, SignalController
from module1_simulation.engine.vehicles import (
    DEFAULT_MIN_HEADWAY_M,
    DEFAULT_SAFETY_GAP_M,
    DeadlockEvent,
    ObstacleSpec,
    VehicleState,
    assign_route_to_location,
    build_default_fleet,
    fully_blocked_edges,
    step_vehicles,
    sync_vehicle_geometry,
)
from module1_simulation.engine.world import EngineConfig, RejectedCallEvent, TrafficWorld

__all__ = [
    "DEFAULT_MIN_HEADWAY_M",
    "DEFAULT_SAFETY_GAP_M",
    "DeadlockEvent",
    "EngineConfig",
    "ObstacleSpec",
    "PassengerState",
    "RejectedCallEvent",
    "ReplayRecorder",
    "RoadGraph",
    "RoadLocation",
    "RoutePlan",
    "RouteSegment",
    "SignalColor",
    "SignalController",
    "TrafficWorld",
    "VehicleState",
    "assign_route_to_location",
    "build_default_fleet",
    "fully_blocked_edges",
    "step_vehicles",
    "sync_vehicle_geometry",
]
