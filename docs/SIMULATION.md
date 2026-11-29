# Module 1: Python Traffic Simulation Engine (`module1_simulation/engine`)

## 1. Role & Single Source of Truth
`module1_simulation/engine` is the authoritative Python state engine for vehicle movement, road graph topology, traffic signal phases, passenger lifecycles, incentive budget reservations, and the simulation clock. Unity (`module1_simulation/unity`) replays the validated JSONL logs produced by this engine without computing independent physics or dispatch outcomes.

## 2. Architecture
- [`roads.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module1_simulation/engine/roads.py): Builds `RoadGraph` directly from `CityConfig` (`configs/city.yaml`), converts `(edge_id, offset_m)` ↔ `(x_m, z_m, yaw_deg, zone_id)` via `SpatialTransformer`, computes stop-line offsets (`edge.length_m - edge.stop_line_offset_m`), and runs deterministic Dijkstra shortest-path routing (`NoRouteError` when unreachable, `OutOfCityError` outside bounds).
- [`signals.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module1_simulation/engine/signals.py): `SignalController` computes deterministic EW/NS signal phases (`green`, `yellow`, `red`, `remaining_s`) from `elapsed_s + offset_s mod cycle_s`.
- [`vehicles.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module1_simulation/engine/vehicles.py): Implements `VehicleState`, `ObstacleSpec`, `build_default_fleet` (V01: 3 `taxi`, 20 `general` across 4 body types × 5, 1 `autonomous` counted separately), and `step_vehicles` enforcing:
  - Stop-line compliance (no red/yellow crossing once upstream of stop line)
  - Car-following headway (`DEFAULT_MIN_HEADWAY_M = 6.5m`, no overlapping or passing in the same lane)
  - Multi-lane obstacle avoidance and single-lane / blocked-lane stops before `obs.stop_offset()`
  - Deadlock detection (`deadlock_threshold_ticks`) with `reroute_then_yield` or `fail_explicit` (`RunStatus.FAILED`).
- [`passengers.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module1_simulation/engine/passengers.py): Tracks passenger states `waiting -> assigned -> onboard -> completed | cancelled` and wait-time accumulation (frozen at boarding).
- [`world.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module1_simulation/engine/world.py): `TrafficWorld` implements `common.protocols.SimulationEngine` (`advance_to`, `snapshot`, `apply`, `export_replay`) obeying `SAME_TIMESTAMP_ORDER`:
  1. `call_release`
  2. `signal_and_movement`
  3. `observation_close`
  4. `forecast_issue`
  5. `policy_decide_and_apply`
- [`replay.py`](file:///Users/kjy/.gemini/antigravity-cli/worktrees/ebba3988-b57f-478a-bdf1-18edfe96c732/swarm-w2-engine-619dabd7/module1_simulation/engine/replay.py): `ReplayRecorder` emits `ReplayHeader` + ordered `ReplayFrame` JSONL validated via `common.replay.write_replay_log` and `load_replay_log`.

## 3. Taxi State & Budget Invariants
- Allowed transitions: `idle -> to_pickup -> occupied -> idle` and `idle -> repositioning -> idle`.
- Double-assignment and double-repositioning are strictly rejected.
- Incentive budget satisfies `remaining_budget + reserved_budget + spent_budget == total_budget` at all times; unsettled reservations at run termination are refunded via `settle_pending_reservations()`.
