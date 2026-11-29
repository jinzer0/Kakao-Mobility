"""Frozen identifier, Asia/Seoul timezone, [start, end) bucket, and engine tick contracts."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from common.errors import DuplicateIdError, SchemaValidationError

ASIA_SEOUL = ZoneInfo("Asia/Seoul")

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ZONE_PATTERN = re.compile(r"^\(([0-2]),([0-2])\)$")


def validate_identifier(value: str, *, field_name: str) -> str:
    """Validate canonical identifier format (run_id, call_id, vehicle_id)."""
    if not isinstance(value, str) or not _ID_PATTERN.match(value):
        raise SchemaValidationError(
            f"Invalid {field_name}: {value!r} (must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,63}}$)"
        )
    return value


def validate_run_id(run_id: str) -> str:
    return validate_identifier(run_id, field_name="run_id")


def validate_call_id(call_id: str) -> str:
    return validate_identifier(call_id, field_name="call_id")


def validate_vehicle_id(vehicle_id: str) -> str:
    return validate_identifier(vehicle_id, field_name="vehicle_id")


def parse_zone_id(zone_id: str) -> tuple[int, int]:
    """Parse '(row,col)' into (row, col) for the 3x3 city grid."""
    if not isinstance(zone_id, str):
        raise SchemaValidationError(f"zone_id must be a string, got {type(zone_id).__name__}")
    match = _ZONE_PATTERN.match(zone_id)
    if not match:
        raise SchemaValidationError(
            f"Invalid zone_id {zone_id!r}; expected '(r,c)' with r,c in 0..2"
        )
    return int(match.group(1)), int(match.group(2))


def format_zone_id(row: int, col: int) -> str:
    """Format (row, col) into canonical '(row,col)' zone_id."""
    if not (0 <= row <= 2 and 0 <= col <= 2):
        raise SchemaValidationError(f"Zone indices out of 3x3 range: row={row}, col={col}")
    return f"({row},{col})"


def validate_zone_id(zone_id: str) -> str:
    row, col = parse_zone_id(zone_id)
    return format_zone_id(row, col)


def ensure_unique_ids(ids: Iterable[str], *, label: str = "id") -> list[str]:
    """Ensure all IDs in a sequence are unique, raising DuplicateIdError otherwise."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in ids:
        if item in seen:
            raise DuplicateIdError(f"Duplicate {label} detected: {item!r}")
        seen.add(item)
        ordered.append(item)
    return ordered


def ensure_tz_aware(dt: datetime) -> datetime:
    """Require a timezone-aware datetime."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise SchemaValidationError(f"Naive datetime is forbidden; timezone required: {dt!r}")
    return dt


def to_kst(dt: datetime) -> datetime:
    """Convert any timezone-aware datetime to Asia/Seoul."""
    return ensure_tz_aware(dt).astimezone(ASIA_SEOUL)


def parse_kst_timestamp(value: str | datetime) -> datetime:
    """Parse an ISO-8601 tz-aware string or datetime into Asia/Seoul."""
    if isinstance(value, datetime):
        return to_kst(value)
    if not isinstance(value, str):
        raise SchemaValidationError(f"Expected ISO-8601 string or datetime, got {type(value)}")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SchemaValidationError(f"Invalid ISO-8601 timestamp {value!r}: {exc}") from exc
    return to_kst(parsed)


def format_kst_timestamp(dt: datetime) -> str:
    """Format a tz-aware datetime in canonical Asia/Seoul ISO-8601."""
    return to_kst(dt).isoformat()


@dataclass(frozen=True)
class TimeBucket:
    """Half-open time interval [start, end) in Asia/Seoul."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        start_kst = to_kst(self.start)
        end_kst = to_kst(self.end)
        if end_kst <= start_kst:
            raise SchemaValidationError(
                f"TimeBucket requires end > start, got start={start_kst}, end={end_kst}"
            )
        object.__setattr__(self, "start", start_kst)
        object.__setattr__(self, "end", end_kst)

    @property
    def duration_s(self) -> int:
        delta = self.end - self.start
        seconds = delta.total_seconds()
        if not seconds.is_integer():
            raise SchemaValidationError(f"TimeBucket duration must be whole seconds: {seconds}")
        return int(seconds)

    def contains(self, ts: datetime) -> bool:
        """Half-open membership check: start <= ts < end."""
        ts_kst = to_kst(ts)
        return self.start <= ts_kst < self.end


def floor_to_bucket(ts: datetime, step_s: int = 300) -> TimeBucket:
    """Floor a tz-aware timestamp to its containing [start, start + step_s) bucket."""
    if step_s <= 0:
        raise SchemaValidationError(f"step_s must be positive, got {step_s}")
    kst = to_kst(ts)
    epoch_s = int(kst.timestamp())
    floored_epoch = (epoch_s // step_s) * step_s
    start = datetime.fromtimestamp(floored_epoch, tz=ASIA_SEOUL)
    end = start + timedelta(seconds=step_s)
    return TimeBucket(start=start, end=end)


@dataclass(frozen=True)
class SimulationClock:
    """Exact bijection between integer engine ticks and Asia/Seoul timestamps."""

    start_time: datetime
    tick_duration_s: int = 1

    def __post_init__(self) -> None:
        if self.tick_duration_s <= 0:
            raise SchemaValidationError(
                f"tick_duration_s must be positive, got {self.tick_duration_s}"
            )
        object.__setattr__(self, "start_time", to_kst(self.start_time))

    def tick_to_datetime(self, tick: int) -> datetime:
        """Convert integer engine tick (>= 0) to Asia/Seoul datetime."""
        if not isinstance(tick, int) or isinstance(tick, bool) or tick < 0:
            raise SchemaValidationError(f"tick must be a non-negative int, got {tick!r}")
        return self.start_time + timedelta(seconds=tick * self.tick_duration_s)

    def tick_to_iso(self, tick: int) -> str:
        """Convert integer engine tick to canonical Asia/Seoul ISO-8601 string."""
        return format_kst_timestamp(self.tick_to_datetime(tick))

    def datetime_to_tick(self, ts: datetime | str) -> int:
        """Convert a tz-aware timestamp to an exact integer engine tick."""
        kst = parse_kst_timestamp(ts)
        delta_s = (kst - self.start_time).total_seconds()
        if delta_s < 0:
            raise SchemaValidationError(
                f"Timestamp {kst.isoformat()} precedes start {self.start_time.isoformat()}"
            )
        ticks_float = delta_s / self.tick_duration_s
        if abs(ticks_float - round(ticks_float)) > 1e-9:
            raise SchemaValidationError(
                f"Timestamp {kst.isoformat()} not aligned to tick_duration_s={self.tick_duration_s}"
            )
        return int(round(ticks_float))
