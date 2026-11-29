"""Passenger lifecycle state machine: waiting -> assigned -> onboard -> completed | cancelled."""

from __future__ import annotations

from dataclasses import dataclass

from common.ids_time import validate_call_id, validate_zone_id
from common.protocols import CallRecord, PassengerStatus
from common.replay import PassengerReplayState
from module1_simulation.engine.roads import RoadLocation


@dataclass
class PassengerState:
    """Authoritative passenger/call lifecycle tracked inside SimulationEngine."""

    passenger_id: str
    call_record: CallRecord
    requested_tick: int
    pickup_location: RoadLocation
    dropoff_location: RoadLocation
    status: PassengerStatus = PassengerStatus.WAITING
    assigned_vehicle_id: str | None = None
    assigned_tick: int | None = None
    pickup_tick: int | None = None
    completed_tick: int | None = None
    cancelled_tick: int | None = None
    cancellation_reason: str | None = None
    wait_s: float = 0.0
    trip_distance_m: float = 0.0
    pickup_distance_m: float | None = None

    def __post_init__(self) -> None:
        validate_call_id(self.call_record.call_id)
        validate_zone_id(self.call_record.origin_zone_id)
        validate_zone_id(self.call_record.dest_zone_id)

    def current_coords(self) -> tuple[float, float, str]:
        if self.status in (PassengerStatus.COMPLETED,):
            return (
                self.call_record.dest_x_m,
                self.call_record.dest_z_m,
                self.call_record.dest_zone_id,
            )
        return (
            self.call_record.origin_x_m,
            self.call_record.origin_z_m,
            self.call_record.origin_zone_id,
        )

    def to_replay_state(
        self,
        *,
        x_override: float | None = None,
        z_override: float | None = None,
        zone_override: str | None = None,
    ) -> PassengerReplayState:
        x_m, z_m, zone_id = self.current_coords()
        if x_override is not None and z_override is not None and zone_override is not None:
            x_m, z_m, zone_id = x_override, z_override, zone_override
        return PassengerReplayState(
            passenger_id=self.passenger_id,
            call_id=self.call_record.call_id,
            status=self.status,
            x_m=float(x_m),
            y_m=0.0,
            z_m=float(z_m),
            zone_id=zone_id,
            assigned_vehicle_id=self.assigned_vehicle_id,
            wait_s=float(self.wait_s),
        )
