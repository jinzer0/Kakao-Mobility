"""DispatchPolicy implementations: Policies A (baseline), B (repo), C (incentive), D (RL)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from common.protocols import (
    CallRecord,
    DispatchPolicy,
    FleetSnapshot,
    ForecastBatch,
    PolicyProposal,
    RepositionProposal,
)
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, CityConfig
from common.storage import read_yaml
from module1_simulation.engine.roads import RoadGraph
from module4_dispatch.driver_response import (
    DriverResponseConfig,
    SensitivityLevel,
    evaluate_driver_acceptance,
)
from module4_dispatch.imbalance import compute_zone_pressure
from module4_dispatch.incentives import allocate_round_incentives, compute_zone_incentives
from module4_dispatch.matching import match_waiting_calls
from module4_dispatch.reposition import plan_repositions
from module4_dispatch.rl_value import RLValueConfig, RLValueDispatchPolicy, ZoneValueNetwork
from module4_dispatch.supply import SupplyDemandEstimate, estimate_supply_and_demand


class MatchingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_pickup_eta_s: float = Field(gt=0.0, default=600.0)
    taxi_speed_mps: float = Field(gt=0.0, default=13.89)
    allow_dispatch_while_repositioning: bool = False


class SupplyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    horizon_s: float = Field(gt=0.0, default=1800.0)
    avg_service_time_s: float = Field(gt=0.0, default=900.0)


class ImbalanceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    smoothing_c: float = Field(gt=0.0, default=1.0)


class RepositionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shortage_weight: float = Field(ge=0.0, default=1.0)
    travel_cost_per_s: float = Field(ge=0.0, default=0.02)
    cooldown_s: int = Field(ge=0, default=120)
    max_reposition_distance_m: float = Field(gt=0.0, default=400.0)
    max_reposition_vehicles_per_round: int = Field(ge=0, default=2)
    min_pressure_threshold: float = Field(ge=0.0, default=0.1)


class IncentivesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha: float = Field(ge=0.0, default=500.0)
    bonus_max: float = Field(ge=0.0, default=5000.0)
    round_budget_cap: float = Field(ge=0.0, default=10000.0)
    per_vehicle_cap: float = Field(ge=0.0, default=5000.0)
    total_budget: float = Field(ge=0.0, default=50000.0)


class DriverResponseSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sensitivity: SensitivityLevel = "medium"
    base_logit: float = -0.2
    incentive_coef: float = 0.0008
    travel_time_coef: float = -0.006
    driver_pref_std: float = Field(ge=0.0, default=0.3)
    sensitivity_scales: dict[str, float] = Field(
        default_factory=lambda: {"none": 0.0, "low": 0.5, "medium": 1.0, "high": 2.0}
    )

    def to_runtime_config(self) -> DriverResponseConfig:
        return DriverResponseConfig(
            sensitivity=self.sensitivity,
            base_logit=self.base_logit,
            incentive_coef=self.incentive_coef,
            travel_time_coef=self.travel_time_coef,
            driver_pref_std=self.driver_pref_std,
            sensitivity_scales=dict(self.sensitivity_scales),
        )


class EconomicsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_fare: float = Field(ge=0.0, default=4800.0)
    fare_per_km: float = Field(ge=0.0, default=1000.0)
    cost_per_km: float = Field(ge=0.0, default=180.0)


def _default_sensitivity_levels() -> list[SensitivityLevel]:
    return ["none", "low", "medium", "high"]


class SensitivitySweepsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    driver_sensitivity: list[SensitivityLevel] = Field(
        default_factory=_default_sensitivity_levels
    )
    taxi_fleet_sizes: list[int] = Field(default_factory=lambda: [2, 3, 5])


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    duration_s: int = Field(gt=0, default=1800)
    decision_interval_s: int = Field(gt=0, default=30)
    forecast_interval_s: int = Field(gt=0, default=300)
    max_wait_s: int = Field(gt=0, default=600)
    pickup_dwell_s: int = Field(ge=0, default=10)
    dropoff_dwell_s: int = Field(ge=0, default=8)
    default_seeds: list[int] = Field(default_factory=lambda: list(range(101, 111)))
    scenarios: list[str] = Field(
        default_factory=lambda: [
            "normal",
            "concentrated_demand",
            "rain",
            "announced_event",
            "unannounced_event",
            "obstacle",
        ]
    )
    sensitivity_sweeps: SensitivitySweepsConfig = Field(default_factory=SensitivitySweepsConfig)


class DispatchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1.0.0"
    matching: MatchingConfig = Field(default_factory=MatchingConfig)
    supply: SupplyConfig = Field(default_factory=SupplyConfig)
    imbalance: ImbalanceConfig = Field(default_factory=ImbalanceConfig)
    reposition: RepositionConfig = Field(default_factory=RepositionConfig)
    incentives: IncentivesConfig = Field(default_factory=IncentivesConfig)
    driver_response: DriverResponseSettings = Field(default_factory=DriverResponseSettings)
    economics: EconomicsConfig = Field(default_factory=EconomicsConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    rl_value: RLValueConfig = Field(default_factory=RLValueConfig)


def load_dispatch_config(path: Path | str = "configs/dispatch.yaml") -> DispatchConfig:
    """Load and validate configs/dispatch.yaml."""
    raw = read_yaml(path)
    return DispatchConfig.model_validate(raw)


class BaselineDispatchPolicy(DispatchPolicy):
    """Policy A: Reactive nearest-taxi matching only (no repositioning, no incentives)."""

    def __init__(
        self,
        city_config: CityConfig,
        dispatch_config: DispatchConfig | None = None,
        *,
        blocked_edges: set[str] | None = None,
    ) -> None:
        self.city_config = city_config
        self.road_graph = RoadGraph(city_config)
        self.config = dispatch_config or DispatchConfig()
        self.blocked_edges = set(blocked_edges or ())
        self.last_supply_estimate: SupplyDemandEstimate | None = None
        self.last_rejected_offers: list[tuple[str, str, float]] = []

    @property
    def policy_name(self) -> Literal["A_baseline"]:
        return "A_baseline"

    def decide(
        self,
        snapshot: FleetSnapshot,
        waiting_calls: Sequence[CallRecord],
        forecast: ForecastBatch | None,
        random_context: KeyedRandomContext,
    ) -> PolicyProposal:
        del random_context
        self.last_rejected_offers = []
        match_res = match_waiting_calls(
            snapshot,
            waiting_calls,
            self.road_graph,
            max_pickup_eta_s=self.config.matching.max_pickup_eta_s,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )
        supply_est = estimate_supply_and_demand(
            snapshot,
            forecast,
            self.road_graph,
            horizon_s=self.config.supply.horizon_s,
            avg_service_time_s=self.config.supply.avg_service_time_s,
            tick_duration_s=self.city_config.simulation_clock.tick_duration_s,
            assigned_vehicle_ids=match_res.assigned_vehicle_ids,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )
        self.last_supply_estimate = supply_est
        pressures = compute_zone_pressure(
            supply_est.demand_30m,
            supply_est.capacity_30m,
            smoothing_c=self.config.imbalance.smoothing_c,
        )
        return PolicyProposal(
            policy_name="A_baseline",
            tick=snapshot.tick,
            timestamp=snapshot.timestamp,
            assignments=match_res.assignments,
            repositions=[],
            zone_pressure=pressures,
            zone_incentive={zid: 0.0 for zid in ZONE_IDS},
        )


class _PredictiveRepositionPolicyBase(DispatchPolicy):
    """Shared implementation for Policy B and C ensuring identical matching & driver response."""

    _use_dynamic_incentives: bool

    def __init__(
        self,
        city_config: CityConfig,
        dispatch_config: DispatchConfig | None = None,
        *,
        blocked_edges: set[str] | None = None,
    ) -> None:
        self.city_config = city_config
        self.road_graph = RoadGraph(city_config)
        self.config = dispatch_config or DispatchConfig()
        self.blocked_edges = set(blocked_edges or ())
        self.last_supply_estimate: SupplyDemandEstimate | None = None
        self.last_rejected_offers: list[tuple[str, str, float]] = []

    def decide(
        self,
        snapshot: FleetSnapshot,
        waiting_calls: Sequence[CallRecord],
        forecast: ForecastBatch | None,
        random_context: KeyedRandomContext,
    ) -> PolicyProposal:
        self.last_rejected_offers = []
        # 1. Nearest-taxi matching for active waiting calls
        match_res = match_waiting_calls(
            snapshot,
            waiting_calls,
            self.road_graph,
            max_pickup_eta_s=self.config.matching.max_pickup_eta_s,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )

        # 2. Compute 30m demand and capacity (including newly assigned taxis & existing repositions)
        supply_est = estimate_supply_and_demand(
            snapshot,
            forecast,
            self.road_graph,
            horizon_s=self.config.supply.horizon_s,
            avg_service_time_s=self.config.supply.avg_service_time_s,
            tick_duration_s=self.city_config.simulation_clock.tick_duration_s,
            assigned_vehicle_ids=match_res.assigned_vehicle_ids,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )
        self.last_supply_estimate = supply_est

        pressures = compute_zone_pressure(
            supply_est.demand_30m,
            supply_est.capacity_30m,
            smoothing_c=self.config.imbalance.smoothing_c,
        )

        # 3. Zone bonuses (strictly 0 for Policy B; capped formula for Policy C)
        if self._use_dynamic_incentives:
            zone_bonus = compute_zone_incentives(
                pressures,
                alpha=self.config.incentives.alpha,
                bonus_max=self.config.incentives.bonus_max,
                remaining_budget=snapshot.remaining_budget,
            )
        else:
            zone_bonus = {zid: 0.0 for zid in ZONE_IDS}

        # 4. Plan minimum-cost repositions for remaining idle taxis
        candidates = plan_repositions(
            snapshot,
            self.road_graph,
            supply_est.demand_30m,
            supply_est.capacity_30m,
            exclude_vehicle_ids=match_res.assigned_vehicle_ids,
            horizon_s=self.config.supply.horizon_s,
            avg_service_time_s=self.config.supply.avg_service_time_s,
            shortage_weight=self.config.reposition.shortage_weight,
            travel_cost_per_s=self.config.reposition.travel_cost_per_s,
            max_distance_m=self.config.reposition.max_reposition_distance_m,
            max_vehicles=self.config.reposition.max_reposition_vehicles_per_round,
            min_pressure_threshold=self.config.reposition.min_pressure_threshold,
            smoothing_c=self.config.imbalance.smoothing_c,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )

        # 5. Allocate per-vehicle incentives bounded by caps
        if self._use_dynamic_incentives:
            allocated = allocate_round_incentives(
                candidates,
                zone_bonus,
                remaining_budget=snapshot.remaining_budget,
                round_budget_cap=self.config.incentives.round_budget_cap,
                per_vehicle_cap=self.config.incentives.per_vehicle_cap,
            )
        else:
            allocated = {c.vehicle_id: 0.0 for c in candidates}

        # 6. Evaluate driver acceptance using IDENTICAL driver response function & RNG key
        driver_cfg = self.config.driver_response.to_runtime_config()
        repositions: list[RepositionProposal] = []
        for cand in candidates:
            bonus = allocated.get(cand.vehicle_id, 0.0)
            accepted, prob = evaluate_driver_acceptance(
                vehicle_id=cand.vehicle_id,
                decision_tick=snapshot.tick,
                bonus=bonus,
                travel_time_s=cand.eta_s,
                random_context=random_context,
                config=driver_cfg,
            )
            if accepted:
                repositions.append(
                    RepositionProposal(
                        vehicle_id=cand.vehicle_id,
                        target_zone_id=cand.target_zone_id,
                        incentive_amount=float(bonus),
                        pressure_score=float(cand.pressure_before),
                        acceptance_prob=float(prob),
                    )
                )
            else:
                self.last_rejected_offers.append(
                    (cand.vehicle_id, cand.target_zone_id, float(bonus))
                )

        proposal_name: Literal["B_reposition_zero_bonus", "C_dynamic_incentive"] = (
            "C_dynamic_incentive" if self._use_dynamic_incentives else "B_reposition_zero_bonus"
        )
        return PolicyProposal(
            policy_name=proposal_name,
            tick=snapshot.tick,
            timestamp=snapshot.timestamp,
            assignments=match_res.assignments,
            repositions=repositions,
            zone_pressure=pressures,
            zone_incentive=zone_bonus,
        )


class PredictiveRepositionZeroBonusPolicy(_PredictiveRepositionPolicyBase):
    """Policy B: Forecast-based repositioning with bonus=0 and shared driver response."""

    _use_dynamic_incentives = False

    @property
    def policy_name(self) -> Literal["B_reposition_zero_bonus"]:
        return "B_reposition_zero_bonus"


class DynamicIncentivePolicy(_PredictiveRepositionPolicyBase):
    """Policy C: Forecast-based repositioning with dynamic incentives and shared driver response."""

    _use_dynamic_incentives = True

    @property
    def policy_name(self) -> Literal["C_dynamic_incentive"]:
        return "C_dynamic_incentive"


def build_policy(
    policy_name: Literal[
        "A_baseline",
        "B_reposition_zero_bonus",
        "C_dynamic_incentive",
        "D_rl_value_dispatch",
    ],
    city_config: CityConfig,
    dispatch_config: DispatchConfig | None = None,
    *,
    blocked_edges: set[str] | None = None,
    rl_checkpoint_dir: Path | str | None = None,
    value_network: ZoneValueNetwork | None = None,
    device: str = "cpu",
) -> (
    BaselineDispatchPolicy
    | PredictiveRepositionZeroBonusPolicy
    | DynamicIncentivePolicy
    | RLValueDispatchPolicy
):
    """Factory creating Policy A, B, C, or D from canonical policy name."""
    if policy_name == "A_baseline":
        return BaselineDispatchPolicy(city_config, dispatch_config, blocked_edges=blocked_edges)
    if policy_name == "B_reposition_zero_bonus":
        return PredictiveRepositionZeroBonusPolicy(
            city_config, dispatch_config, blocked_edges=blocked_edges
        )
    if policy_name == "C_dynamic_incentive":
        return DynamicIncentivePolicy(city_config, dispatch_config, blocked_edges=blocked_edges)
    if policy_name == "D_rl_value_dispatch":
        return RLValueDispatchPolicy(
            city_config,
            dispatch_config,
            blocked_edges=blocked_edges,
            value_network=value_network,
            rl_checkpoint_dir=rl_checkpoint_dir,
            device=device,
        )
    raise ValueError(f"Unknown policy_name: {policy_name!r}")
