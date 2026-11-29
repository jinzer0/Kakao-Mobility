"""Frozen cross-module protocols: Forecast, DispatchPolicy, and SimulationEngine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from common.errors import (
    DuplicateIdError,
    FutureLeakageError,
    NonFiniteValueError,
    SchemaValidationError,
)
from common.features import FORECAST_HORIZON_STEPS, NUM_ZONES
from common.ids_time import (
    ensure_unique_ids,
    format_kst_timestamp,
    parse_kst_timestamp,
    validate_call_id,
    validate_vehicle_id,
    validate_zone_id,
)
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS

# Exact deterministic processing order when multiple events occur at the same timestamp/tick.
SAME_TIMESTAMP_ORDER: tuple[str, ...] = (
    "call_release",
    "signal_and_movement",
    "observation_close",
    "forecast_issue",
    "policy_decide_and_apply",
)


class VehicleRole(str, Enum):
    TAXI = "taxi"
    GENERAL = "general"
    AUTONOMOUS = "autonomous"


class TaxiStatus(str, Enum):
    IDLE = "idle"
    TO_PICKUP = "to_pickup"
    OCCUPIED = "occupied"
    REPOSITIONING = "repositioning"


class PassengerStatus(str, Enum):
    WAITING = "waiting"
    ASSIGNED = "assigned"
    ONBOARD = "onboard"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class CallRecord(BaseModel):
    """Canonical call request record shared across data generator, engine, and dispatch."""

    model_config = ConfigDict(extra="forbid")

    call_id: str
    requested_at: str
    origin_x_m: float
    origin_z_m: float
    origin_lat: float
    origin_lon: float
    origin_zone_id: str
    origin_geohash: str
    dest_x_m: float
    dest_z_m: float
    dest_lat: float
    dest_lon: float
    dest_zone_id: str
    dest_geohash: str
    max_wait_s: int = Field(gt=0, default=600)
    is_synthetic: bool = True
    is_test_fixture: bool = False
    seed: int = 0

    @model_validator(mode="after")
    def _validate_fields(self) -> CallRecord:
        validate_call_id(self.call_id)
        parse_kst_timestamp(self.requested_at)
        validate_zone_id(self.origin_zone_id)
        validate_zone_id(self.dest_zone_id)
        return self


class ForecastBatch(BaseModel):
    """Frozen forecast output contract: [B, 6, 9] non-negative finite predictions."""

    model_config = ConfigDict(extra="forbid")

    issued_at: list[str]
    predictions: list[list[list[float]]]  # [B, 6, 9]
    step_s: int = Field(default=300, gt=0)
    zone_order: list[str] = Field(default_factory=lambda: list(ZONE_IDS))
    model_version: str
    data_version: str
    feature_schema_hash: str
    is_test_fixture: bool = False

    @model_validator(mode="after")
    def _validate_shape_and_values(self) -> ForecastBatch:
        if tuple(self.zone_order) != ZONE_IDS:
            raise SchemaValidationError(f"zone_order must match canonical {list(ZONE_IDS)}")
        arr = np.asarray(self.predictions, dtype=np.float64)
        if arr.ndim != 3:
            raise SchemaValidationError(f"predictions must be 3D [B, 6, 9], got {arr.shape}")
        batch, horizon, zones = arr.shape
        if batch != len(self.issued_at) or batch <= 0:
            raise SchemaValidationError(
                f"issued_at length ({len(self.issued_at)}) must match batch size ({batch}) >= 1"
            )
        if horizon != FORECAST_HORIZON_STEPS or zones != NUM_ZONES:
            raise SchemaValidationError(
                f"Expected shape [B, {FORECAST_HORIZON_STEPS}, {NUM_ZONES}], got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise NonFiniteValueError("Forecast predictions contain NaN or Infinity")
        if np.any(arr < 0.0):
            raise SchemaValidationError("Forecast predictions must be non-negative (>= 0)")
        for ts in self.issued_at:
            parse_kst_timestamp(ts)
        return self

    def to_numpy(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        return np.asarray(self.predictions, dtype=np.float32)

    def to_long_frame(self) -> pd.DataFrame:
        """Flatten [B, 6, 9] into canonical long-form Parquet schema."""
        rows: list[dict[str, Any]] = []
        for b_idx, issued_str in enumerate(self.issued_at):
            issued_dt = parse_kst_timestamp(issued_str)
            issued_iso = format_kst_timestamp(issued_dt)
            for h_idx in range(FORECAST_HORIZON_STEPS):
                target_start = issued_dt + timedelta(seconds=h_idx * self.step_s)
                target_end = target_start + timedelta(seconds=self.step_s)
                for z_idx, zone_id in enumerate(ZONE_IDS):
                    rows.append(
                        {
                            "issued_at": issued_iso,
                            "target_start": format_kst_timestamp(target_start),
                            "target_end": format_kst_timestamp(target_end),
                            "horizon_step": h_idx + 1,
                            "zone_id": zone_id,
                            "predicted_calls": float(self.predictions[b_idx][h_idx][z_idx]),
                            "model_version": self.model_version,
                            "data_version": self.data_version,
                            "feature_schema_hash": self.feature_schema_hash,
                            "is_test_fixture": self.is_test_fixture,
                        }
                    )
        return pd.DataFrame(rows)


def assert_no_future_leakage(
    as_of: datetime | str,
    available_timestamps: Sequence[datetime | str],
    *,
    label: str = "known_external",
) -> None:
    """Raise FutureLeakageError if any record has available_at > as_of."""
    cutoff = parse_kst_timestamp(as_of)
    for idx, ts in enumerate(available_timestamps):
        avail = parse_kst_timestamp(ts)
        if avail > cutoff:
            raise FutureLeakageError(
                f"Future leakage in {label}[{idx}]: available_at={avail.isoformat()} > "
                f"as_of={cutoff.isoformat()}"
            )


@runtime_checkable
class ForecastProvider(Protocol):
    """Protocol implemented by Module 3 (W1) and consumed by Module 4 (W2) / scripts."""

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Mapping[str, Any] | None = None,
    ) -> ForecastBatch:
        """Return [B, 6, 9] non-negative finite forecasts strictly using info <= as_of."""
        ...


class VehicleSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vehicle_id: str
    role: VehicleRole
    body_type: str
    status: TaxiStatus
    edge_id: str
    offset_m: float = Field(ge=0.0)
    x_m: float
    z_m: float
    heading_deg: float
    speed_mps: float = Field(ge=0.0)
    zone_id: str
    assigned_call_id: str | None = None
    reposition_target_zone: str | None = None
    available_at_tick: int | None = Field(default=None, ge=0)
    cooldown_until_tick: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_ids(self) -> VehicleSnapshot:
        validate_vehicle_id(self.vehicle_id)
        validate_zone_id(self.zone_id)
        if self.assigned_call_id is not None:
            validate_call_id(self.assigned_call_id)
        if self.reposition_target_zone is not None:
            validate_zone_id(self.reposition_target_zone)
        return self


class FleetSnapshot(BaseModel):
    """Authoritative simulation snapshot produced by Python SimulationEngine."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    tick: int = Field(ge=0)
    timestamp: str
    city_config_hash: str
    vehicles: list[VehicleSnapshot]
    waiting_call_ids: list[str]
    remaining_budget: float = Field(ge=0.0)
    reserved_budget: float = Field(ge=0.0, default=0.0)

    @model_validator(mode="after")
    def _check_unique(self) -> FleetSnapshot:
        parse_kst_timestamp(self.timestamp)
        ensure_unique_ids([v.vehicle_id for v in self.vehicles], label="vehicle_id")
        ensure_unique_ids(self.waiting_call_ids, label="waiting_call_id")
        return self


class DispatchAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    call_id: str
    vehicle_id: str
    estimated_pickup_s: float = Field(ge=0.0)


class RepositionProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vehicle_id: str
    target_zone_id: str
    incentive_amount: float = Field(ge=0.0, default=0.0)
    pressure_score: float = Field(ge=0.0, default=0.0)
    acceptance_prob: float = Field(ge=0.0, le=1.0, default=1.0)


class PolicyProposal(BaseModel):
    """Decisions proposed by DispatchPolicy; applied exclusively by Python SimulationEngine."""

    model_config = ConfigDict(extra="forbid")

    policy_name: Literal[
        "A_baseline",
        "B_reposition_zero_bonus",
        "C_dynamic_incentive",
        "D_rl_value_dispatch",
    ]
    tick: int = Field(ge=0)
    timestamp: str
    assignments: list[DispatchAssignment] = Field(default_factory=list)
    repositions: list[RepositionProposal] = Field(default_factory=list)
    zone_pressure: dict[str, float] = Field(default_factory=dict)
    zone_incentive: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_no_double_booking(self) -> PolicyProposal:
        parse_kst_timestamp(self.timestamp)
        assigned_vehicles = [a.vehicle_id for a in self.assignments]
        assigned_calls = [a.call_id for a in self.assignments]
        reposition_vehicles = [r.vehicle_id for r in self.repositions]
        ensure_unique_ids(assigned_vehicles, label="assigned_vehicle_id")
        ensure_unique_ids(assigned_calls, label="assigned_call_id")
        ensure_unique_ids(reposition_vehicles, label="reposition_vehicle_id")
        overlap = set(assigned_vehicles) & set(reposition_vehicles)
        if overlap:
            raise DuplicateIdError(
                f"Vehicles cannot be dispatched and repositioned together: {sorted(overlap)}"
            )
        return self


@runtime_checkable
class DispatchPolicy(Protocol):
    """Protocol implemented by Module 4 (W2). Returns proposed decisions only."""

    @property
    def policy_name(self) -> str: ...

    def decide(
        self,
        snapshot: FleetSnapshot,
        waiting_calls: Sequence[CallRecord],
        forecast: ForecastBatch | None,
        random_context: KeyedRandomContext,
    ) -> PolicyProposal:
        """Propose dispatch/reposition/incentive decisions without mutating engine state."""
        ...


class ApplyResult(BaseModel):
    """Result returned by SimulationEngine.apply(decisions)."""

    model_config = ConfigDict(extra="forbid")

    tick: int = Field(ge=0)
    accepted_assignments: list[str] = Field(default_factory=list)
    rejected_assignments: dict[str, str] = Field(default_factory=dict)
    accepted_repositions: list[str] = Field(default_factory=list)
    rejected_repositions: dict[str, str] = Field(default_factory=dict)
    budget_reserved: float = Field(ge=0.0, default=0.0)
    budget_remaining: float = Field(ge=0.0, default=0.0)


@runtime_checkable
class SimulationEngine(Protocol):
    """Single source of truth for vehicle/passenger/signal/supply/budget state (Module 1 engine)."""

    def advance_to(self, target_tick: int) -> FleetSnapshot:
        """Advance simulation deterministically to target_tick following SAME_TIMESTAMP_ORDER."""
        ...

    def snapshot(self) -> FleetSnapshot:
        """Return current immutable authoritative snapshot."""
        ...

    def apply(self, decisions: PolicyProposal) -> ApplyResult:
        """Validate and apply proposed decisions (reservations, dispatch, incentives)."""
        ...

    def export_replay(self, output_path: Path | str) -> Path:
        """Export validated JSONL replay log conforming to common.replay."""
        ...
