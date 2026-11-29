# Module 4: Dynamic Dispatch, Repositioning & Incentives (`module4_dispatch`)

## 1. Overview & Configuration
`module4_dispatch` implements `common.protocols.DispatchPolicy` without mutating engine state; all proposals (`PolicyProposal`) are validated and applied once by `TrafficWorld`. Configuration is centralized in [`configs/dispatch.yaml`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/configs/dispatch.yaml).

## 2. Components
- [`matching.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/matching.py): Nearest idle taxi by road ETA with deterministic tie-breaking `(eta_s, distance_m, vehicle_id)` and explicit out-of-city / no-route / empty-supply handling.
- [`supply.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/supply.py): Aligns 30-minute demand `D_z` (sum of 6 × 5-min `ForecastBatch` steps) with 30-minute service capacity `C_z` using remaining availability windows and `avg_service_time_s`. Each taxi is counted in at most one zone (repositioning taxis count only in their target zone). Idle taxi counts are reported separately.
- [`imbalance.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/imbalance.py): Computes `pressure_z = max(0, D_z - C_z) / (C_z + 1)`.
- [`reposition.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/reposition.py): Solves min-cost bipartite assignment (`scipy.optimize.linear_sum_assignment`) over marginal shortage-reduction slots vs empty-travel cost, respecting cooldown, max distance, and max vehicles per round.
- [`incentives.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/incentives.py): Computes `bonus_z = clip(alpha * pressure_z, 0, bonus_max)` capped by per-vehicle, per-round, and remaining budget (`0.0` when `remaining_budget <= 0`).
- [`driver_response.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/driver_response.py): Shared logistic acceptance probability using `KeyedRandomContext` keys `(vehicle_id, decision_tick, "driver_reposition_accept")` and per-driver preference keys `(vehicle_id, 0, "driver_preference")`, supporting `none`/`low`/`medium`/`high` sensitivity sweeps.
- [`policies.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/policies.py):
  - `A_baseline` (`BaselineDispatchPolicy`)
  - `B_reposition_zero_bonus` (`PredictiveRepositionZeroBonusPolicy`)
  - `C_dynamic_incentive` (`DynamicIncentivePolicy`)
  Policies B and C share `_PredictiveRepositionPolicyBase`, ensuring identical matching and driver response functions.
- [`metrics.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/metrics.py): Computes `DispatchKPIs` (mean & P95 wait time alongside `wait_cap_s`, `abandoned_count`, and `unserved_rate` to avoid survivor bias; empty/occupied distance, utilization, zone shortage, incentive cost, per-driver net revenue mean & std) and `paired_difference_ci`.
- [`runner.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module4_dispatch/runner.py): `run_closed_loop` and `run_benchmark_suite` covering the 6 base scenarios (`normal`, `concentrated_demand`, `rain`, `announced_event`, `unannounced_event`, `obstacle`).

## 3. Integrating W1's `ForecastProvider` for G3 / G4
```python
from common.spatial import load_city_config
from module4_dispatch import load_dispatch_config, run_benchmark_suite

city_cfg = load_city_config("configs/city.yaml")
dispatch_cfg = load_dispatch_config("configs/dispatch.yaml")

suite = run_benchmark_suite(
    city_config=city_cfg,
    dispatch_config=dispatch_cfg,
    forecast_provider_factory=lambda scenario, seed: w1_forecast_provider,
    output_dir="outputs/g4_benchmark",
)
```
Any object implementing `common.protocols.ForecastProvider.predict(as_of, history, known_external)` can be passed directly into `run_closed_loop(..., forecast_provider=...)` or `run_benchmark_suite(..., forecast_provider_factory=...)`.
