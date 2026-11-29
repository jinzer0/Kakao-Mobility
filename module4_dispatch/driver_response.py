"""Shared keyed-RNG driver acceptance response model for Policy B and Policy C."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from common.rng import KeyedRandomContext

SensitivityLevel = Literal["none", "low", "medium", "high"]

DEFAULT_SENSITIVITY_SCALES: dict[str, float] = {
    "none": 0.0,
    "low": 0.5,
    "medium": 1.0,
    "high": 2.0,
}


@dataclass(frozen=True)
class DriverResponseConfig:
    """Parameters for driver acceptance probability (shared identically across Policy B & C)."""

    sensitivity: SensitivityLevel = "medium"
    base_logit: float = -0.2
    incentive_coef: float = 0.0008
    travel_time_coef: float = -0.006
    driver_pref_std: float = 0.3
    sensitivity_scales: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SENSITIVITY_SCALES)
    )

    @property
    def sensitivity_scale(self) -> float:
        return float(self.sensitivity_scales[self.sensitivity])


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def driver_preference_offset(
    *,
    vehicle_id: str,
    random_context: KeyedRandomContext,
    driver_pref_std: float,
) -> float:
    """Deterministic per-driver preference offset independent of policy or call history."""
    if driver_pref_std <= 0.0:
        return 0.0
    gen = random_context.generator_for(
        vehicle_id=vehicle_id,
        decision_tick=0,
        event_type="driver_preference",
    )
    return float(gen.normal(0.0, driver_pref_std))


def compute_acceptance_probability(
    *,
    vehicle_id: str,
    bonus: float,
    travel_time_s: float,
    random_context: KeyedRandomContext,
    config: DriverResponseConfig | None = None,
) -> float:
    """Compute acceptance probability in [0, 1] as a function of incentive, ETA, and preference."""
    cfg = config or DriverResponseConfig()
    pref = driver_preference_offset(
        vehicle_id=vehicle_id,
        random_context=random_context,
        driver_pref_std=cfg.driver_pref_std,
    )
    bonus_term = cfg.sensitivity_scale * cfg.incentive_coef * max(0.0, float(bonus))
    logit = (
        cfg.base_logit + bonus_term + cfg.travel_time_coef * max(0.0, float(travel_time_s)) + pref
    )
    return float(_sigmoid(logit))


def evaluate_driver_acceptance(
    *,
    vehicle_id: str,
    decision_tick: int,
    bonus: float,
    travel_time_s: float,
    random_context: KeyedRandomContext,
    config: DriverResponseConfig | None = None,
) -> tuple[bool, float]:
    """Evaluate driver acceptance using KeyedRandomContext (identical key for Policy B and C)."""
    prob = compute_acceptance_probability(
        vehicle_id=vehicle_id,
        bonus=bonus,
        travel_time_s=travel_time_s,
        random_context=random_context,
        config=config,
    )
    draw = random_context.uniform(
        vehicle_id=vehicle_id,
        decision_tick=decision_tick,
        event_type="driver_reposition_accept",
    )
    return (draw < prob), prob
