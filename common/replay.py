"""Frozen replay log contract shared by Python SimulationEngine (W2) and Unity (W3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from common.errors import CONTRACT_VERSION, DuplicateIdError, InvalidLogError
from common.ids_time import (
    ensure_unique_ids,
    parse_kst_timestamp,
    validate_run_id,
    validate_vehicle_id,
    validate_zone_id,
)
from common.protocols import PassengerStatus, TaxiStatus, VehicleRole
from common.storage import read_jsonl, write_jsonl

REPLAY_SCHEMA_VERSION: str = "1.0.0"


class VehicleReplayState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    role: VehicleRole
    body_type: str
    status: TaxiStatus
    x_m: float
    y_m: float = 0.0
    z_m: float
    yaw_deg: float
    speed_mps: float = Field(ge=0.0)
    wheel_spin_dps: float = Field(ge=0.0, default=0.0)
    zone_id: str
    assigned_call_id: str | None = None
    reposition_target_zone: str | None = None

    @model_validator(mode="after")
    def _validate_ids(self) -> VehicleReplayState:
        validate_vehicle_id(self.vehicle_id)
        validate_zone_id(self.zone_id)
        return self


class PassengerReplayState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passenger_id: str
    call_id: str | None = None
    status: PassengerStatus
    x_m: float
    y_m: float = 0.0
    z_m: float
    zone_id: str
    assigned_vehicle_id: str | None = None
    wait_s: float = Field(ge=0.0, default=0.0)

    @model_validator(mode="after")
    def _validate_zone(self) -> PassengerReplayState:
        validate_zone_id(self.zone_id)
        return self


class SignalReplayState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signal_id: str
    node_id: str
    ew_state: Literal["green", "yellow", "red"]
    ns_state: Literal["green", "yellow", "red"]
    remaining_s: int = Field(ge=0)


class ZoneHudReplayState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    zone_id: str
    predicted_demand_30m: float = Field(ge=0.0)
    estimated_supply_30m: float = Field(ge=0.0)
    idle_taxis: int = Field(ge=0)
    pressure_score: float = Field(ge=0.0)
    incentive_bonus: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_zone(self) -> ZoneHudReplayState:
        validate_zone_id(self.zone_id)
        return self


class IncentiveReplayEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    vehicle_id: str
    target_zone_id: str
    event_type: Literal["offered", "accepted", "rejected", "paid", "cancelled"]
    amount: float = Field(ge=0.0)
    budget_remaining: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_refs(self) -> IncentiveReplayEvent:
        validate_vehicle_id(self.vehicle_id)
        validate_zone_id(self.target_zone_id)
        return self


class ReplayHeader(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["header"] = "header"
    schema_version: str = REPLAY_SCHEMA_VERSION
    contract_version: str = CONTRACT_VERSION
    run_id: str
    policy_name: str
    city_config_hash: str
    is_test_fixture: bool = False
    start_time: str
    tick_duration_s: int = Field(gt=0, default=1)
    master_seed: int = 0

    @model_validator(mode="after")
    def _validate_header(self) -> ReplayHeader:
        validate_run_id(self.run_id)
        parse_kst_timestamp(self.start_time)
        return self


class ReplayFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["frame"] = "frame"
    event_id: str
    tick: int = Field(ge=0)
    timestamp: str
    vehicles: list[VehicleReplayState]
    passengers: list[PassengerReplayState]
    signals: list[SignalReplayState]
    zone_hud: list[ZoneHudReplayState] = Field(default_factory=list)
    incentive_events: list[IncentiveReplayEvent] = Field(default_factory=list)
    total_waiting_calls: int = Field(ge=0, default=0)
    visible_passenger_pool_count: int = Field(ge=0, default=5)
    remaining_budget: float = Field(ge=0.0, default=0.0)

    @model_validator(mode="after")
    def _validate_frame(self) -> ReplayFrame:
        parse_kst_timestamp(self.timestamp)
        ensure_unique_ids([v.vehicle_id for v in self.vehicles], label="vehicle_id")
        ensure_unique_ids([p.passenger_id for p in self.passengers], label="passenger_id")
        ensure_unique_ids([s.signal_id for s in self.signals], label="signal_id")
        return self


def write_replay_log(
    path: Path | str,
    header: ReplayHeader,
    frames: Sequence[ReplayFrame],
) -> Path:
    """Validate ordering/uniqueness and write replay JSONL (header first, then frames)."""
    seen_event_ids: set[str] = set()
    prev_tick: int | None = None
    for frame in frames:
        if frame.event_id in seen_event_ids:
            raise DuplicateIdError(f"Duplicate frame event_id: {frame.event_id!r}")
        seen_event_ids.add(frame.event_id)
        if prev_tick is not None and frame.tick < prev_tick:
            raise InvalidLogError(
                f"Replay frames out of order: tick {frame.tick} follows tick {prev_tick}"
            )
        prev_tick = frame.tick

    records = [header.model_dump(mode="json")] + [f.model_dump(mode="json") for f in frames]
    return write_jsonl(path, records)


def load_replay_log(
    path: Path | str,
    *,
    expected_city_config_hash: str | None = None,
    allow_sort: bool = False,
) -> tuple[ReplayHeader, list[ReplayFrame]]:
    """Load and strictly validate a replay JSONL log.

    Rejects missing header, schema_version mismatch, city_config_hash mismatch,
    corrupt lines, duplicate event_ids, and out-of-order ticks (unless allow_sort=True).
    """
    raw_records = read_jsonl(path)
    if not raw_records:
        raise InvalidLogError(f"Replay log is empty: {path}")

    first = raw_records[0]
    if first.get("record_type") != "header":
        raise InvalidLogError("First record of replay log must have record_type='header'")
    try:
        header = ReplayHeader.model_validate(first)
    except ValidationError as exc:
        raise InvalidLogError(f"Invalid replay header: {exc}") from exc

    if header.schema_version != REPLAY_SCHEMA_VERSION:
        raise InvalidLogError(
            f"Replay schema_version mismatch: got {header.schema_version!r}, "
            f"expected {REPLAY_SCHEMA_VERSION!r}"
        )
    if (
        expected_city_config_hash is not None
        and header.city_config_hash != expected_city_config_hash
    ):
        raise InvalidLogError(
            f"Replay city_config_hash mismatch: got {header.city_config_hash!r}, "
            f"expected {expected_city_config_hash!r}"
        )

    frames: list[ReplayFrame] = []
    seen_event_ids: set[str] = set()
    prev_tick: int | None = None
    for idx, rec in enumerate(raw_records[1:], start=2):
        if rec.get("record_type") != "frame":
            raise InvalidLogError(
                f"Record line {idx} must have record_type='frame', got {rec.get('record_type')!r}"
            )
        try:
            frame = ReplayFrame.model_validate(rec)
        except (ValidationError, DuplicateIdError) as exc:
            raise InvalidLogError(f"Invalid replay frame at line {idx}: {exc}") from exc
        if frame.event_id in seen_event_ids:
            raise InvalidLogError(f"Duplicate frame event_id at line {idx}: {frame.event_id!r}")
        seen_event_ids.add(frame.event_id)
        if not allow_sort and prev_tick is not None and frame.tick < prev_tick:
            raise InvalidLogError(
                f"Out-of-order replay frame at line {idx}: tick {frame.tick} < previous {prev_tick}"
            )
        prev_tick = frame.tick
        frames.append(frame)

    if allow_sort:
        frames.sort(key=lambda f: (f.tick, f.event_id))

    return header, frames
