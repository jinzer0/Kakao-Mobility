"""Dynamic dispatch, repositioning, incentives, driver response, and evaluation package."""

from module4_dispatch.driver_response import (
    DEFAULT_SENSITIVITY_SCALES,
    DriverResponseConfig,
    SensitivityLevel,
    compute_acceptance_probability,
    driver_preference_offset,
    evaluate_driver_acceptance,
)
from module4_dispatch.imbalance import compute_zone_pressure
from module4_dispatch.incentives import (
    IncentiveBudgetLedger,
    ReservationEntry,
    allocate_round_incentives,
    compute_zone_incentives,
)
from module4_dispatch.matching import MatchingResult, match_waiting_calls
from module4_dispatch.metrics import (
    DispatchKPIs,
    PairedComparisonResult,
    compute_cost_per_incremental_completed_ride,
    compute_dispatch_kpis,
    paired_difference_ci,
)
from module4_dispatch.policies import (
    BaselineDispatchPolicy,
    DispatchConfig,
    DynamicIncentivePolicy,
    PredictiveRepositionZeroBonusPolicy,
    build_policy,
    load_dispatch_config,
)
from module4_dispatch.reposition import RepositionCandidate, plan_repositions
from module4_dispatch.runner import (
    BenchmarkSuiteResult,
    PolicyName,
    ScenarioForecastProvider,
    ScenarioName,
    ScenarioSpec,
    SimulationRunResult,
    default_scenario_spec,
    generate_scenario_calls,
    run_benchmark_suite,
    run_closed_loop,
)
from module4_dispatch.supply import (
    SupplyDemandEstimate,
    estimate_supply_and_demand,
    extract_30m_demand,
)

__all__ = [
    "BaselineDispatchPolicy",
    "BenchmarkSuiteResult",
    "DEFAULT_SENSITIVITY_SCALES",
    "DispatchConfig",
    "DispatchKPIs",
    "DriverResponseConfig",
    "DynamicIncentivePolicy",
    "IncentiveBudgetLedger",
    "MatchingResult",
    "PairedComparisonResult",
    "PolicyName",
    "PredictiveRepositionZeroBonusPolicy",
    "RepositionCandidate",
    "ReservationEntry",
    "ScenarioForecastProvider",
    "ScenarioName",
    "ScenarioSpec",
    "SensitivityLevel",
    "SimulationRunResult",
    "SupplyDemandEstimate",
    "allocate_round_incentives",
    "build_policy",
    "compute_acceptance_probability",
    "compute_cost_per_incremental_completed_ride",
    "compute_dispatch_kpis",
    "compute_zone_incentives",
    "compute_zone_pressure",
    "default_scenario_spec",
    "driver_preference_offset",
    "estimate_supply_and_demand",
    "evaluate_driver_acceptance",
    "extract_30m_demand",
    "generate_scenario_calls",
    "load_dispatch_config",
    "match_waiting_calls",
    "paired_difference_ci",
    "plan_repositions",
    "run_benchmark_suite",
    "run_closed_loop",
]
