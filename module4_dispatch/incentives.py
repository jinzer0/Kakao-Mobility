"""Dynamic incentive computation, budget capping, and reservation ledger."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from common.errors import BudgetExceededError
from common.spatial import ZONE_IDS
from module4_dispatch.reposition import RepositionCandidate


def compute_zone_incentives(
    pressure_by_zone: Mapping[str, float],
    *,
    alpha: float = 500.0,
    bonus_max: float = 5000.0,
    remaining_budget: float = 0.0,
) -> dict[str, float]:
    """Compute bonus_z = clip(alpha * pressure_z, 0, bonus_max), respecting zero budget."""
    if remaining_budget <= 0.0 or bonus_max <= 0.0 or alpha <= 0.0:
        return {zid: 0.0 for zid in ZONE_IDS}
    effective_max = min(float(bonus_max), float(remaining_budget))
    bonuses: dict[str, float] = {}
    for zid in ZONE_IDS:
        p = max(0.0, float(pressure_by_zone.get(zid, 0.0)))
        bonuses[zid] = float(np.clip(alpha * p, 0.0, effective_max))
    return bonuses


def allocate_round_incentives(
    candidates: Sequence[RepositionCandidate],
    zone_bonus: Mapping[str, float],
    *,
    remaining_budget: float,
    round_budget_cap: float = 10000.0,
    per_vehicle_cap: float = 5000.0,
) -> dict[str, float]:
    """Allocate per-vehicle bonuses within round, per-vehicle, and remaining budget caps."""
    if remaining_budget <= 0.0 or round_budget_cap <= 0.0 or per_vehicle_cap <= 0.0:
        return {c.vehicle_id: 0.0 for c in candidates}

    round_avail = min(float(remaining_budget), float(round_budget_cap))
    ordered = sorted(
        candidates,
        key=lambda c: (-c.net_benefit, -c.pressure_before, c.vehicle_id),
    )
    allocated: dict[str, float] = {}
    for cand in ordered:
        raw = max(0.0, float(zone_bonus.get(cand.target_zone_id, 0.0)))
        capped = min(raw, float(per_vehicle_cap), round_avail)
        capped = max(0.0, capped)
        allocated[cand.vehicle_id] = capped
        round_avail = max(0.0, round_avail - capped)
    return allocated


@dataclass
class ReservationEntry:
    reposition_id: str
    vehicle_id: str
    target_zone_id: str
    amount: float
    status: str  # "reserved", "paid", "cancelled"


@dataclass
class IncentiveBudgetLedger:
    """Standalone reservation/payout ledger verifying zero double-payout and budget caps."""

    total_budget: float
    remaining_budget: float = field(init=False)
    reserved_budget: float = 0.0
    spent_budget: float = 0.0
    entries: dict[str, ReservationEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.total_budget < 0.0:
            raise BudgetExceededError(f"total_budget must be >= 0, got {self.total_budget}")
        self.remaining_budget = float(self.total_budget)

    def reserve(
        self, reposition_id: str, vehicle_id: str, target_zone_id: str, amount: float
    ) -> None:
        if reposition_id in self.entries:
            raise BudgetExceededError(f"Duplicate reposition reservation: {reposition_id!r}")
        if amount < 0.0:
            raise BudgetExceededError(f"Negative incentive forbidden: {amount}")
        if amount > self.remaining_budget + 1e-9:
            raise BudgetExceededError(
                f"Insufficient budget: requested {amount}, remaining {self.remaining_budget}"
            )
        self.remaining_budget = max(0.0, self.remaining_budget - amount)
        self.reserved_budget += amount
        self.entries[reposition_id] = ReservationEntry(
            reposition_id=reposition_id,
            vehicle_id=vehicle_id,
            target_zone_id=target_zone_id,
            amount=float(amount),
            status="reserved",
        )

    def payout(self, reposition_id: str) -> float:
        entry = self.entries.get(reposition_id)
        if entry is None:
            raise BudgetExceededError(f"Unknown reposition_id: {reposition_id!r}")
        if entry.status != "reserved":
            raise BudgetExceededError(
                f"Cannot payout reposition {reposition_id!r} in status {entry.status!r}"
            )
        self.reserved_budget = max(0.0, self.reserved_budget - entry.amount)
        self.spent_budget += entry.amount
        entry.status = "paid"
        return entry.amount

    def cancel(self, reposition_id: str) -> float:
        entry = self.entries.get(reposition_id)
        if entry is None:
            raise BudgetExceededError(f"Unknown reposition_id: {reposition_id!r}")
        if entry.status != "reserved":
            raise BudgetExceededError(
                f"Cannot cancel reposition {reposition_id!r} in status {entry.status!r}"
            )
        self.reserved_budget = max(0.0, self.reserved_budget - entry.amount)
        self.remaining_budget += entry.amount
        entry.status = "cancelled"
        return entry.amount
