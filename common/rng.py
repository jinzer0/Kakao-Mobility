"""Deterministic keyed RNG contract for fair cross-policy driver response sampling."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from common.errors import SchemaValidationError


@dataclass(frozen=True)
class KeyedRandomContext:
    """Deterministic RNG keyed by (master_seed, vehicle_id, decision_tick, event_type).

    Using keyed hashing instead of sequential draws guarantees that two policies
    (e.g., Policy B vs Policy C) observe the exact same random uniform draw for a
    given (vehicle_id, decision_tick, event_type) regardless of how many unrelated
    random events occurred earlier in the simulation.
    """

    master_seed: int
    namespace: str = "kakao_mobility_v1"

    def __post_init__(self) -> None:
        if not isinstance(self.master_seed, int) or isinstance(self.master_seed, bool):
            raise SchemaValidationError(
                f"master_seed must be an int, got {type(self.master_seed).__name__}"
            )
        if not self.namespace:
            raise SchemaValidationError("namespace must be non-empty")

    def derive_seed(self, *, vehicle_id: str, decision_tick: int, event_type: str) -> int:
        """Derive a deterministic 64-bit unsigned integer seed from the event key."""
        if not vehicle_id or not event_type:
            raise SchemaValidationError("vehicle_id and event_type must be non-empty strings")
        if (
            not isinstance(decision_tick, int)
            or isinstance(decision_tick, bool)
            or decision_tick < 0
        ):
            raise SchemaValidationError(
                f"decision_tick must be a non-negative int, got {decision_tick!r}"
            )
        key = f"{self.namespace}|{self.master_seed}|{vehicle_id}|{decision_tick}|{event_type}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=False)

    def generator_for(
        self,
        *,
        vehicle_id: str,
        decision_tick: int,
        event_type: str,
    ) -> np.random.Generator:
        """Return an isolated numpy Generator for the given event key."""
        seed = self.derive_seed(
            vehicle_id=vehicle_id,
            decision_tick=decision_tick,
            event_type=event_type,
        )
        return np.random.default_rng(seed)

    def uniform(self, *, vehicle_id: str, decision_tick: int, event_type: str) -> float:
        """Draw a single deterministic float in [0.0, 1.0) for the given event key."""
        rng = self.generator_for(
            vehicle_id=vehicle_id,
            decision_tick=decision_tick,
            event_type=event_type,
        )
        return float(rng.random())
