"""Authoritative Python SimulationEngine (single source of truth for state and clock)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from common.errors import (
    BudgetExceededError,
    DuplicateIdError,
    NoRouteError,
    OutOfCityError,
    RunStatus,
    SchemaValidationError,
    WaitRule,
)
from common.ids_time import (
    SimulationClock,
    format_kst_timestamp,
    parse_kst_timestamp,
    validate_run_id,
)
from common.protocols import (
    ApplyResult,
    CallRecord,
    FleetSnapshot,
    ForecastBatch,
    PassengerStatus,
    PolicyProposal,
    SimulationEngine,
    TaxiStatus,
    VehicleRole,
)
from common.replay import IncentiveReplayEvent, PassengerReplayState, ZoneHudReplayState
from common.spatial import ZONE_IDS, ZONE_INDEX, CityConfig, compute_city_config_hash
from module1_simulation.engine.passengers import PassengerState
from module1_simulation.engine.replay import ReplayRecorder
from module1_simulation.engine.roads import RoadGraph, RoadLocation
from module1_simulation.engine.signals import SignalController
from module1_simulation.engine.vehicles import (
    DEFAULT_MIN_HEADWAY_M,
    DEFAULT_SAFETY_GAP_M,
    DeadlockEvent,
    ObstacleSpec,
    VehicleState,
    assign_route_to_location,
    build_default_fleet,
    fully_blocked_edges,
    step_vehicles,
    sync_vehicle_geometry,
)


@dataclass(frozen=True)
class RejectedCallEvent:
    """Call rejected upon arrival due to OutOfCityError or NoRouteError."""

    call_id: str
    tick: int
    rule: WaitRule
    reason: str


@dataclass(frozen=True)
class EngineConfig:
    """Operational parameters for TrafficWorld."""

    pickup_dwell_s: int = 10
    dropoff_dwell_s: int = 8
    reposition_cooldown_s: int = 120
    allow_dispatch_while_repositioning: bool = False
    cancel_assigned_on_max_wait: bool = True
    visible_passenger_pool_count: int = 5
    min_headway_m: float = DEFAULT_MIN_HEADWAY_M
    safety_gap_m: float = DEFAULT_SAFETY_GAP_M
    deadlock_threshold_ticks: int = 30
    deadlock_policy: Literal["reroute_then_yield", "fail_explicit"] = "reroute_then_yield"
    strict_budget: bool = True
    base_fare: float = 4800.0
    fare_per_km: float = 1000.0
    cost_per_km: float = 180.0
    replay_stride_ticks: int = 1


class TrafficWorld(SimulationEngine):
    """Single source of truth for vehicle, passenger, signal, supply, and incentive state."""

    def __init__(
        self,
        *,
        city_config: CityConfig,
        run_id: str,
        start_time: str,
        policy_name: str = "A_baseline",
        master_seed: int = 0,
        total_budget: float = 50000.0,
        vehicles: list[VehicleState] | None = None,
        obstacles: list[ObstacleSpec] | None = None,
        calls: Sequence[CallRecord] | None = None,
        engine_config: EngineConfig | None = None,
        is_test_fixture: bool = False,
    ) -> None:
        validate_run_id(run_id)
        if total_budget < 0.0:
            raise SchemaValidationError(f"total_budget must be >= 0, got {total_budget}")

        self.city_config = city_config
        self.city_config_hash = compute_city_config_hash(city_config)
        self.run_id = run_id
        self.policy_name = policy_name
        self.master_seed = master_seed
        self.config = engine_config or EngineConfig()

        start_dt = parse_kst_timestamp(start_time)
        self.clock = SimulationClock(
            start_time=start_dt,
            tick_duration_s=city_config.simulation_clock.tick_duration_s,
        )
        self.road_graph = RoadGraph(city_config)
        self.signals = SignalController(city_config)
        self.obstacles: list[ObstacleSpec] = list(obstacles or [])

        if vehicles is None:
            self._vehicles_list = build_default_fleet(self.road_graph, master_seed=master_seed)
        else:
            self._vehicles_list = list(vehicles)
            for v in self._vehicles_list:
                sync_vehicle_geometry(v, self.road_graph)

        self._vehicles: dict[str, VehicleState] = {}
        for v in self._vehicles_list:
            if v.vehicle_id in self._vehicles:
                raise DuplicateIdError(f"Duplicate vehicle_id: {v.vehicle_id!r}")
            self._vehicles[v.vehicle_id] = v

        self._current_tick: int = 0
        self._tick_0_released: bool = False
        self.run_status: RunStatus = RunStatus.RUNNING
        self.termination_reason: str | None = None

        # Budget & incentive reservation state (strict conservation invariant)
        self.total_budget: float = float(total_budget)
        self.remaining_budget: float = float(total_budget)
        self.reserved_budget: float = 0.0
        self.spent_budget: float = 0.0
        self._incentive_seq: int = 0
        self._reposition_seq: int = 0
        self._paid_reposition_ids: set[str] = set()
        self._tick_incentive_events: list[IncentiveReplayEvent] = []
        self.incentive_history: list[IncentiveReplayEvent] = []
        self.reposition_accepted_count: int = 0
        self.reposition_rejected_count: int = 0
        self.reposition_completed_count: int = 0
        self.reposition_cancelled_count: int = 0
        self.reposition_productive_count: int = 0
        self.reposition_wasted_count: int = 0
        self._hud_rounds: int = 0
        self._hud_demand_sum: float = 0.0
        self._hud_supply_sum: float = 0.0
        self._hud_pressure_sum: float = 0.0

        # Call & passenger state
        self._scheduled_calls: dict[int, list[CallRecord]] = {}
        self._seen_call_ids: set[str] = set()
        self._passengers: dict[str, PassengerState] = {}
        self._rejected_calls: list[RejectedCallEvent] = []
        self._deadlock_events: list[DeadlockEvent] = []
        self._latest_zone_hud: dict[str, ZoneHudReplayState] = {
            zid: ZoneHudReplayState(
                zone_id=zid,
                predicted_demand_30m=0.0,
                estimated_supply_30m=0.0,
                idle_taxis=sum(
                    1
                    for v in self._vehicles_list
                    if v.role == VehicleRole.TAXI
                    and v.status == TaxiStatus.IDLE
                    and v.zone_id == zid
                ),
                pressure_score=0.0,
                incentive_bonus=0.0,
            )
            for zid in ZONE_IDS
        }

        if calls:
            self.schedule_calls(calls)

        self._recorder = ReplayRecorder(
            run_id=run_id,
            policy_name=policy_name,
            city_config=city_config,
            start_time=format_kst_timestamp(start_dt),
            master_seed=master_seed,
            is_test_fixture=is_test_fixture,
        )

    @property
    def current_tick(self) -> int:
        return self._current_tick

    @property
    def vehicles(self) -> dict[str, VehicleState]:
        return self._vehicles

    @property
    def passengers(self) -> dict[str, PassengerState]:
        return self._passengers

    @property
    def rejected_calls(self) -> list[RejectedCallEvent]:
        return list(self._rejected_calls)

    @property
    def deadlock_events(self) -> list[DeadlockEvent]:
        return list(self._deadlock_events)

    def schedule_calls(self, calls: Sequence[CallRecord]) -> None:
        """Schedule exogenous CallRecords to be released at their requested_at ticks."""
        for call in calls:
            if call.call_id in self._seen_call_ids:
                raise DuplicateIdError(f"Duplicate call_id scheduled: {call.call_id!r}")
            self._seen_call_ids.add(call.call_id)
            req_dt = parse_kst_timestamp(call.requested_at)
            delta_s = (req_dt - self.clock.start_time).total_seconds()
            req_tick = max(0, int(math.floor(delta_s / self.clock.tick_duration_s)))
            self._scheduled_calls.setdefault(req_tick, []).append(call)
        for tick_list in self._scheduled_calls.values():
            tick_list.sort(key=lambda c: (c.requested_at, c.call_id))

    def waiting_calls(self) -> list[CallRecord]:
        """Return currently waiting CallRecords sorted deterministically."""
        waiting = [
            p.call_record for p in self._passengers.values() if p.status == PassengerStatus.WAITING
        ]
        waiting.sort(key=lambda c: (c.requested_at, c.call_id))
        return waiting

    def update_zone_hud_from_proposal(
        self,
        *,
        proposal: PolicyProposal,
        forecast: ForecastBatch | None = None,
        estimated_supply_by_zone: dict[str, float] | None = None,
    ) -> None:
        """Update zone HUD fields (demand, supply, idle_taxis, pressure, bonus) for replay."""
        demand_by_zone = {zid: 0.0 for zid in ZONE_IDS}
        if forecast is not None:
            arr = forecast.to_numpy()[0]  # [6, 9]
            sums = arr.sum(axis=0)
            for idx, zid in enumerate(ZONE_IDS):
                demand_by_zone[zid] = float(sums[idx])

        supply_by_zone = estimated_supply_by_zone or {zid: 0.0 for zid in ZONE_IDS}
        self._hud_rounds += 1
        for zid in ZONE_IDS:
            d_val = max(0.0, float(demand_by_zone.get(zid, 0.0)))
            s_val = max(0.0, float(supply_by_zone.get(zid, 0.0)))
            p_val = max(0.0, float(proposal.zone_pressure.get(zid, 0.0)))
            self._hud_demand_sum += d_val
            self._hud_supply_sum += s_val
            self._hud_pressure_sum += p_val
            idle_cnt = sum(
                1
                for v in self._vehicles_list
                if v.role == VehicleRole.TAXI and v.status == TaxiStatus.IDLE and v.zone_id == zid
            )
            self._latest_zone_hud[zid] = ZoneHudReplayState(
                zone_id=zid,
                predicted_demand_30m=d_val,
                estimated_supply_30m=s_val,
                idle_taxis=idle_cnt,
                pressure_score=p_val,
                incentive_bonus=max(0.0, float(proposal.zone_incentive.get(zid, 0.0))),
            )

    def record_incentive_offer_rejection(
        self,
        *,
        vehicle_id: str,
        target_zone_id: str,
        amount: float,
    ) -> IncentiveReplayEvent:
        """Record an incentive offer that was rejected by driver response (zero budget change)."""
        self.reposition_rejected_count += 1
        evt = self._emit_incentive_event(
            vehicle_id=vehicle_id,
            target_zone_id=target_zone_id,
            event_type="rejected",
            amount=amount,
        )
        return evt

    def _emit_incentive_event(
        self,
        *,
        vehicle_id: str,
        target_zone_id: str,
        event_type: Literal["offered", "accepted", "rejected", "paid", "cancelled"],
        amount: float,
    ) -> IncentiveReplayEvent:
        self._incentive_seq += 1
        evt = IncentiveReplayEvent(
            event_id=f"inc_{self._incentive_seq:06d}",
            vehicle_id=vehicle_id,
            target_zone_id=target_zone_id,
            event_type=event_type,
            amount=max(0.0, float(amount)),
            budget_remaining=max(0.0, float(self.remaining_budget)),
        )
        self._tick_incentive_events.append(evt)
        self.incentive_history.append(evt)
        return evt

    def _assert_budget_invariant(self) -> None:
        total_now = self.remaining_budget + self.reserved_budget + self.spent_budget
        if (
            self.remaining_budget < -1e-6
            or self.reserved_budget < -1e-6
            or self.spent_budget < -1e-6
            or abs(total_now - self.total_budget) > 1e-4
        ):
            raise BudgetExceededError(
                f"Budget invariant violated: remaining={self.remaining_budget}, "
                f"reserved={self.reserved_budget}, spent={self.spent_budget}, "
                f"total={self.total_budget}"
            )

    def _release_calls_for_tick(self, tick: int) -> None:
        calls = self._scheduled_calls.pop(tick, [])
        blocked = fully_blocked_edges(self.road_graph, self.obstacles)
        for call in calls:
            if not self.road_graph.spatial.is_in_city(call.origin_x_m, call.origin_z_m):
                self._rejected_calls.append(
                    RejectedCallEvent(
                        call_id=call.call_id,
                        tick=tick,
                        rule=WaitRule.REJECT_OUT_OF_CITY,
                        reason="origin_out_of_city",
                    )
                )
                continue
            if not self.road_graph.spatial.is_in_city(call.dest_x_m, call.dest_z_m):
                self._rejected_calls.append(
                    RejectedCallEvent(
                        call_id=call.call_id,
                        tick=tick,
                        rule=WaitRule.REJECT_OUT_OF_CITY,
                        reason="dest_out_of_city",
                    )
                )
                continue
            try:
                pickup_loc = self.road_graph.coords_to_location(
                    call.origin_x_m,
                    call.origin_z_m,
                    preferred_zone_id=call.origin_zone_id,
                )
                dropoff_loc = self.road_graph.coords_to_location(
                    call.dest_x_m,
                    call.dest_z_m,
                    preferred_zone_id=call.dest_zone_id,
                )
                plan = self.road_graph.plan_route(
                    pickup_loc,
                    dropoff_loc,
                    blocked_edges=blocked,
                )
            except (OutOfCityError, NoRouteError) as exc:
                self._rejected_calls.append(
                    RejectedCallEvent(
                        call_id=call.call_id,
                        tick=tick,
                        rule=WaitRule.REJECT_NO_ROUTE,
                        reason=str(exc),
                    )
                )
                continue

            pax_idx = len(self._passengers) + 1
            pax = PassengerState(
                passenger_id=f"pax_{pax_idx:04d}",
                call_record=call,
                requested_tick=tick,
                pickup_location=pickup_loc,
                dropoff_location=dropoff_loc,
                status=PassengerStatus.WAITING,
                trip_distance_m=plan.total_distance_m,
            )
            self._passengers[call.call_id] = pax

    def _settle_reposition_payout(self, vehicle: VehicleState) -> None:
        """Pay reserved incentive exactly once when taxi fulfills reposition arrival."""
        repo_id = vehicle.active_reposition_id
        amount = vehicle.reserved_incentive_amount
        target_zone = vehicle.reposition_target_zone or vehicle.zone_id
        if repo_id is not None and amount > 0.0:
            if repo_id in self._paid_reposition_ids:
                raise BudgetExceededError(f"Duplicate incentive payout attempted for {repo_id!r}")
            self._paid_reposition_ids.add(repo_id)
            self.reserved_budget = max(0.0, self.reserved_budget - amount)
            self.spent_budget += amount
            vehicle.incentive_revenue += amount
            self._emit_incentive_event(
                vehicle_id=vehicle.vehicle_id,
                target_zone_id=target_zone,
                event_type="paid",
                amount=amount,
            )
            self._assert_budget_invariant()
        vehicle.active_reposition_id = None
        vehicle.reserved_incentive_amount = 0.0
        vehicle.reposition_target_zone = None

    def _cancel_reposition_reservation(self, vehicle: VehicleState) -> None:
        """Refund reserved incentive back to remaining_budget on cancel or failure."""
        if vehicle.status == TaxiStatus.REPOSITIONING:
            self.reposition_cancelled_count += 1
            self.reposition_wasted_count += 1
        amount = vehicle.reserved_incentive_amount
        target_zone = vehicle.reposition_target_zone or vehicle.zone_id
        if amount > 0.0:
            self.reserved_budget = max(0.0, self.reserved_budget - amount)
            self.remaining_budget += amount
            self._emit_incentive_event(
                vehicle_id=vehicle.vehicle_id,
                target_zone_id=target_zone,
                event_type="cancelled",
                amount=amount,
            )
            self._assert_budget_invariant()
        vehicle.active_reposition_id = None
        vehicle.reserved_incentive_amount = 0.0
        vehicle.reposition_target_zone = None

    def settle_pending_reservations(self) -> None:
        """Release any unsettled incentive reservations at end of simulation run."""
        for v in self._vehicles_list:
            if v.role == VehicleRole.TAXI and (
                v.status == TaxiStatus.REPOSITIONING or v.reserved_incentive_amount > 0.0
            ):
                self._cancel_reposition_reservation(v)
                if v.status == TaxiStatus.REPOSITIONING:
                    v.status = TaxiStatus.IDLE
                    v.target_location = None
                    v.route_edges = []
                    v.available_at_tick = None
            if v.role == VehicleRole.TAXI and v.pending_reposition_target_zone is not None:
                self.reposition_wasted_count += 1
                v.pending_reposition_target_zone = None

    def _process_arrivals_and_waits(self, tick: int) -> None:
        dt = float(self.clock.tick_duration_s)
        pickup_dwell_ticks = max(0, int(math.ceil(self.config.pickup_dwell_s / dt)))
        dropoff_dwell_ticks = max(0, int(math.ceil(self.config.dropoff_dwell_s / dt)))
        cooldown_ticks = max(0, int(math.ceil(self.config.reposition_cooldown_s / dt)))
        blocked = fully_blocked_edges(self.road_graph, self.obstacles)

        # 1. Vehicle arrivals
        for v in self._vehicles_list:
            if v.role != VehicleRole.TAXI or v.dwell_remaining_ticks > 0:
                continue
            if v.target_location is None or v.route_edges:
                continue
            if (
                v.edge_id != v.target_location.edge_id
                or abs(v.offset_m - v.target_location.offset_m) > 1e-3
            ):
                continue

            if v.status == TaxiStatus.TO_PICKUP:
                assert v.assigned_call_id is not None
                pax = self._passengers[v.assigned_call_id]
                try:
                    trip_eta_s = assign_route_to_location(
                        v,
                        pax.dropoff_location,
                        self.road_graph,
                        blocked_edges=blocked,
                    )
                except NoRouteError:
                    # Dropoff became completely blocked; cancel assignment safely
                    pax.status = PassengerStatus.CANCELLED
                    pax.cancelled_tick = tick
                    pax.cancellation_reason = "no_route_to_dropoff"
                    pax.assigned_vehicle_id = None
                    v.status = TaxiStatus.IDLE
                    v.assigned_call_id = None
                    v.target_location = None
                    v.route_edges = []
                    v.available_at_tick = None
                    continue
                pax.status = PassengerStatus.ONBOARD
                pax.pickup_tick = tick
                v.status = TaxiStatus.OCCUPIED
                v.dwell_remaining_ticks = pickup_dwell_ticks
                v.speed_mps = 0.0
                eta_ticks = int(
                    math.ceil(
                        (trip_eta_s + self.config.pickup_dwell_s + self.config.dropoff_dwell_s) / dt
                    )
                )
                v.available_at_tick = tick + eta_ticks

            elif v.status == TaxiStatus.OCCUPIED:
                assert v.assigned_call_id is not None
                pax = self._passengers[v.assigned_call_id]
                pax.status = PassengerStatus.COMPLETED
                pax.completed_tick = tick
                pax.assigned_vehicle_id = None
                v.completed_trips += 1
                v.fare_revenue += (
                    self.config.base_fare + (pax.trip_distance_m / 1000.0) * self.config.fare_per_km
                )
                v.status = TaxiStatus.IDLE
                v.assigned_call_id = None
                v.target_location = None
                v.route_edges = []
                v.available_at_tick = None
                v.dwell_remaining_ticks = dropoff_dwell_ticks
                v.speed_mps = 0.0

            elif v.status == TaxiStatus.REPOSITIONING:
                v.pending_reposition_target_zone = v.reposition_target_zone or v.zone_id
                self.reposition_completed_count += 1
                self._settle_reposition_payout(v)
                v.status = TaxiStatus.IDLE
                v.target_location = None
                v.route_edges = []
                v.available_at_tick = None
                v.cooldown_until_tick = tick + cooldown_ticks
                v.speed_mps = 0.0

        # 2. Passenger wait time & max_wait_s abandonment
        for pax in self._passengers.values():
            if pax.status == PassengerStatus.WAITING or (pax.status == PassengerStatus.ASSIGNED):
                pax.wait_s = float((tick - pax.requested_tick) * dt)
                should_abandon = pax.wait_s >= float(pax.call_record.max_wait_s) and (
                    pax.status == PassengerStatus.WAITING or self.config.cancel_assigned_on_max_wait
                )
                if should_abandon:
                    if pax.assigned_vehicle_id is not None:
                        taxi = self._vehicles[pax.assigned_vehicle_id]
                        if taxi.assigned_call_id == pax.call_record.call_id:
                            taxi.status = TaxiStatus.IDLE
                            taxi.assigned_call_id = None
                            taxi.target_location = None
                            taxi.route_edges = []
                            taxi.available_at_tick = None
                    pax.status = PassengerStatus.CANCELLED
                    pax.cancelled_tick = tick
                    pax.cancellation_reason = "max_wait_exceeded"
                    pax.assigned_vehicle_id = None

    def _capture_replay_frame(self, tick: int) -> None:
        if self.config.replay_stride_ticks > 1 and (
            tick % self.config.replay_stride_ticks != 0 and not self._tick_incentive_events
        ):
            return

        # Build visible passenger list (active first, up to pool size when overflowing)
        active = [
            p
            for p in self._passengers.values()
            if p.status
            in (PassengerStatus.WAITING, PassengerStatus.ASSIGNED, PassengerStatus.ONBOARD)
        ]
        recent_done = [
            p
            for p in self._passengers.values()
            if p.status in (PassengerStatus.COMPLETED, PassengerStatus.CANCELLED)
        ]
        active.sort(key=lambda p: (p.requested_tick, p.passenger_id))
        recent_done.sort(
            key=lambda p: (-(p.completed_tick or p.cancelled_tick or 0), p.passenger_id)
        )

        pool_cap = max(self.config.visible_passenger_pool_count, len(active))
        selected = (active + recent_done)[:pool_cap] if (active or recent_done) else []
        pax_states: list[PassengerReplayState] = []
        for pax in selected:
            if pax.status == PassengerStatus.ONBOARD and pax.assigned_vehicle_id is not None:
                car = self._vehicles[pax.assigned_vehicle_id]
                pax_states.append(
                    pax.to_replay_state(
                        x_override=car.x_m,
                        z_override=car.z_m,
                        zone_override=car.zone_id,
                    )
                )
            else:
                pax_states.append(pax.to_replay_state())

        # Refresh idle taxi counts in zone HUD
        for zid in ZONE_IDS:
            idle_cnt = sum(
                1
                for v in self._vehicles_list
                if v.role == VehicleRole.TAXI and v.status == TaxiStatus.IDLE and v.zone_id == zid
            )
            prev_hud = self._latest_zone_hud[zid]
            self._latest_zone_hud[zid] = ZoneHudReplayState(
                zone_id=zid,
                predicted_demand_30m=prev_hud.predicted_demand_30m,
                estimated_supply_30m=prev_hud.estimated_supply_30m,
                idle_taxis=idle_cnt,
                pressure_score=prev_hud.pressure_score,
                incentive_bonus=prev_hud.incentive_bonus,
            )

        total_waiting = sum(
            1 for p in self._passengers.values() if p.status == PassengerStatus.WAITING
        )
        self._recorder.record_frame(
            tick=tick,
            timestamp=self.clock.tick_to_iso(tick),
            vehicles=[v.to_replay_state() for v in self._vehicles_list],
            passengers=pax_states,
            signals=self.signals.all_states(tick),
            zone_hud=[self._latest_zone_hud[zid] for zid in ZONE_IDS],
            incentive_events=self._tick_incentive_events,
            total_waiting_calls=total_waiting,
            visible_passenger_pool_count=self.config.visible_passenger_pool_count,
            remaining_budget=self.remaining_budget,
        )
        self._tick_incentive_events = []

    def advance_to(self, target_tick: int) -> FleetSnapshot:
        """Advance simulation deterministically to target_tick following SAME_TIMESTAMP_ORDER."""
        if target_tick < self._current_tick:
            raise SchemaValidationError(
                f"Cannot advance backwards: target={target_tick} < current={self._current_tick}"
            )
        if not self._tick_0_released:
            self._release_calls_for_tick(0)
            self._tick_0_released = True

        if target_tick == self._current_tick:
            return self.snapshot()

        for next_tick in range(self._current_tick + 1, target_tick + 1):
            # Finalize previous tick's replay frame (includes any apply() decisions at prev_tick)
            self._capture_replay_frame(self._current_tick)

            # SAME_TIMESTAMP_ORDER:
            # 1. call_release
            self._release_calls_for_tick(next_tick)

            # 2. signal_and_movement
            dls = step_vehicles(
                self._vehicles_list,
                self.road_graph,
                self.signals,
                self.obstacles,
                tick=next_tick,
                tick_duration_s=self.clock.tick_duration_s,
                min_headway_m=self.config.min_headway_m,
                safety_gap_m=self.config.safety_gap_m,
                deadlock_threshold_ticks=self.config.deadlock_threshold_ticks,
                deadlock_policy=self.config.deadlock_policy,
            )
            if dls:
                self._deadlock_events.extend(dls)
                if self.config.deadlock_policy == "fail_explicit":
                    self.run_status = RunStatus.FAILED
                    self.termination_reason = (
                        f"deadlock_detected:{dls[0].vehicle_id}:{dls[0].edge_id}"
                    )
                    raise NoRouteError(self.termination_reason)

            # 3. observation_close (arrivals, wait updates, abandonments)
            self._process_arrivals_and_waits(next_tick)
            self._current_tick = next_tick

        return self.snapshot()

    def snapshot(self) -> FleetSnapshot:
        """Return current immutable authoritative FleetSnapshot."""
        waiting_ids = [c.call_id for c in self.waiting_calls()]
        return FleetSnapshot(
            run_id=self.run_id,
            tick=self._current_tick,
            timestamp=self.clock.tick_to_iso(self._current_tick),
            city_config_hash=self.city_config_hash,
            vehicles=[
                v.to_snapshot()
                for v in sorted(self._vehicles_list, key=lambda item: item.vehicle_id)
            ],
            waiting_call_ids=waiting_ids,
            remaining_budget=float(self.remaining_budget),
            reserved_budget=float(self.reserved_budget),
        )

    def apply(self, decisions: PolicyProposal) -> ApplyResult:
        """Validate and apply proposed decisions (reservations, dispatch, incentives)."""
        if decisions.tick != self._current_tick:
            raise SchemaValidationError(
                f"PolicyProposal tick {decisions.tick} != engine current_tick {self._current_tick}"
            )
        if not self._tick_0_released and self._current_tick == 0:
            self._release_calls_for_tick(0)
            self._tick_0_released = True

        dt = float(self.clock.tick_duration_s)
        blocked = fully_blocked_edges(self.road_graph, self.obstacles)

        accepted_assignments: list[str] = []
        rejected_assignments: dict[str, str] = {}
        accepted_repositions: list[str] = []
        rejected_repositions: dict[str, str] = {}
        newly_reserved = 0.0

        # 1. Apply dispatch assignments
        for asgn in decisions.assignments:
            pax = self._passengers.get(asgn.call_id)
            if pax is None:
                rejected_assignments[asgn.call_id] = "unknown_call"
                continue
            if pax.status != PassengerStatus.WAITING:
                rejected_assignments[asgn.call_id] = f"call_not_waiting:{pax.status.value}"
                continue
            taxi = self._vehicles.get(asgn.vehicle_id)
            if taxi is None or taxi.role != VehicleRole.TAXI:
                rejected_assignments[asgn.call_id] = "invalid_taxi"
                continue
            if taxi.assigned_call_id is not None:
                rejected_assignments[asgn.call_id] = "taxi_already_assigned"
                continue
            eligible_reposition = (
                self.config.allow_dispatch_while_repositioning
                and taxi.status == TaxiStatus.REPOSITIONING
            )
            if taxi.status != TaxiStatus.IDLE and not eligible_reposition:
                rejected_assignments[asgn.call_id] = f"taxi_busy:{taxi.status.value}"
                continue

            if eligible_reposition:
                self._cancel_reposition_reservation(taxi)

            try:
                pickup_plan = self.road_graph.plan_route(
                    RoadLocation(edge_id=taxi.edge_id, offset_m=taxi.offset_m),
                    pax.pickup_location,
                    speed_mps=taxi.max_speed_mps,
                    blocked_edges=blocked,
                )
                pickup_eta_s = assign_route_to_location(
                    taxi,
                    pax.pickup_location,
                    self.road_graph,
                    blocked_edges=blocked,
                )
                trip_eta_s = self.road_graph.estimate_eta_s(
                    pax.pickup_location,
                    pax.dropoff_location,
                    speed_mps=taxi.max_speed_mps,
                    blocked_edges=blocked,
                )
            except NoRouteError:
                rejected_assignments[asgn.call_id] = "no_route_to_pickup"
                continue

            if taxi.pending_reposition_target_zone is not None:
                if pax.call_record.origin_zone_id == taxi.pending_reposition_target_zone:
                    self.reposition_productive_count += 1
                else:
                    self.reposition_wasted_count += 1
                taxi.pending_reposition_target_zone = None

            taxi.status = TaxiStatus.TO_PICKUP
            taxi.assigned_call_id = pax.call_record.call_id
            taxi.reposition_target_zone = None
            taxi.dwell_remaining_ticks = 0
            eta_ticks = int(
                math.ceil(
                    (
                        pickup_eta_s
                        + self.config.pickup_dwell_s
                        + trip_eta_s
                        + self.config.dropoff_dwell_s
                    )
                    / dt
                )
            )
            taxi.available_at_tick = self._current_tick + eta_ticks

            pax.status = PassengerStatus.ASSIGNED
            pax.assigned_vehicle_id = taxi.vehicle_id
            pax.assigned_tick = self._current_tick
            pax.pickup_distance_m = float(pickup_plan.total_distance_m)
            accepted_assignments.append(asgn.call_id)

        # 2. Apply repositioning & reserve incentives
        for repo in decisions.repositions:
            taxi = self._vehicles.get(repo.vehicle_id)
            if taxi is None or taxi.role != VehicleRole.TAXI:
                rejected_repositions[repo.vehicle_id] = "invalid_taxi"
                continue
            if taxi.status != TaxiStatus.IDLE or taxi.assigned_call_id is not None:
                rejected_repositions[repo.vehicle_id] = f"taxi_not_idle:{taxi.status.value}"
                continue
            if self._current_tick < taxi.cooldown_until_tick:
                rejected_repositions[repo.vehicle_id] = "cooldown_active"
                continue
            if repo.target_zone_id not in ZONE_INDEX:
                rejected_repositions[repo.vehicle_id] = "invalid_zone"
                continue

            amount = float(repo.incentive_amount)
            if amount < 0.0 or not math.isfinite(amount):
                rejected_repositions[repo.vehicle_id] = "invalid_incentive_amount"
                continue
            if amount > self.remaining_budget + 1e-9:
                if self.config.strict_budget:
                    raise BudgetExceededError(
                        f"Incentive {amount} exceeds remaining budget {self.remaining_budget}"
                    )
                rejected_repositions[repo.vehicle_id] = "budget_exceeded"
                continue

            target_loc = self.road_graph.zone_stop_location(repo.target_zone_id)
            try:
                repo_eta_s = assign_route_to_location(
                    taxi,
                    target_loc,
                    self.road_graph,
                    blocked_edges=blocked,
                )
            except NoRouteError:
                rejected_repositions[repo.vehicle_id] = "no_route_to_zone"
                continue

            if taxi.pending_reposition_target_zone is not None:
                self.reposition_wasted_count += 1
                taxi.pending_reposition_target_zone = None

            self._reposition_seq += 1
            self.reposition_accepted_count += 1
            repo_id = f"repo_{self._current_tick:06d}_{self._reposition_seq:04d}"
            taxi.status = TaxiStatus.REPOSITIONING
            taxi.reposition_target_zone = repo.target_zone_id
            taxi.active_reposition_id = repo_id
            taxi.reserved_incentive_amount = amount
            taxi.dwell_remaining_ticks = 0
            taxi.available_at_tick = self._current_tick + int(math.ceil(repo_eta_s / dt))

            if amount > 0.0:
                self.remaining_budget = max(0.0, self.remaining_budget - amount)
                self.reserved_budget += amount
                newly_reserved += amount
                self._emit_incentive_event(
                    vehicle_id=taxi.vehicle_id,
                    target_zone_id=repo.target_zone_id,
                    event_type="accepted",
                    amount=amount,
                )
                self._assert_budget_invariant()

            accepted_repositions.append(taxi.vehicle_id)

        return ApplyResult(
            tick=self._current_tick,
            accepted_assignments=accepted_assignments,
            rejected_assignments=rejected_assignments,
            accepted_repositions=accepted_repositions,
            rejected_repositions=rejected_repositions,
            budget_reserved=float(newly_reserved),
            budget_remaining=float(self.remaining_budget),
        )

    def export_replay(self, output_path: Path | str) -> Path:
        """Finalize current frame and export validated JSONL replay log."""
        if not self._tick_0_released and self._current_tick == 0:
            self._release_calls_for_tick(0)
            self._tick_0_released = True
        self._capture_replay_frame(self._current_tick)
        return self._recorder.export(output_path)

    def mark_succeeded(self) -> None:
        """Settle open reservations and mark run succeeded only if no failure occurred."""
        if self.run_status == RunStatus.FAILED:
            raise SchemaValidationError(
                f"Cannot mark failed run as succeeded: {self.termination_reason}"
            )
        self.settle_pending_reservations()
        self._capture_replay_frame(self._current_tick)
        self.run_status = RunStatus.SUCCEEDED
