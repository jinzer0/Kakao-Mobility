"""Dispatch KPI computation (wait/dispatch latency, distance, supply/demand, ROI, paired CIs)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from common.protocols import PassengerStatus, TaxiStatus, VehicleRole
from common.spatial import ZONE_IDS
from module1_simulation.engine.world import TrafficWorld


@dataclass(frozen=True)
class DispatchKPIs:
    """Complete operational, economic, and fairness metrics for a simulation run (V09-V12)."""

    run_id: str
    policy_name: str
    total_calls: int
    rejected_calls: int
    completed_count: int
    completed_calls: int
    boarded_count: int
    abandoned_count: int
    unserved_at_end_count: int
    unserved_rate: float | None
    mean_dispatch_time_s: float | None
    p95_dispatch_time_s: float | None
    mean_wait_s: float | None
    p95_wait_s: float | None
    p99_wait_s: float | None
    wait_cap_s: int | None
    mean_pickup_distance_m: float | None
    p95_pickup_distance_m: float | None
    reposition_empty_distance_m: float
    empty_distance_m: float
    occupied_distance_m: float
    total_taxi_distance_m: float
    empty_distance_ratio: float | None
    deadhead_ratio: float | None
    utilization: float
    busy_utilization: float
    occupied_utilization: float
    zone_shortage: dict[str, int]
    zone_shortage_std: float
    mean_demand_per_zone: float
    mean_supply_per_zone: float
    mean_pressure: float
    total_incentive_cost: float
    incentive_cost: float
    incentive_reserved: float
    incentive_refunded: float
    incentive_payout_count: int
    incentive_cancelled_count: int
    reposition_accepted_count: int
    reposition_rejected_count: int
    reposition_productive_count: int
    reposition_wasted_count: int
    reposition_accept_rate: float | None
    wasted_reposition_rate: float | None
    driver_net_revenues: dict[str, float]
    driver_net_revenue_mean: float
    driver_net_revenue_std: float


@dataclass(frozen=True)
class PairedComparisonResult:
    """Paired difference and confidence interval across matched simulation seeds."""

    metric_name: str
    n_pairs: int
    mean_diff: float
    std_diff: float
    se_diff: float
    ci_95_low: float | None
    ci_95_high: float | None
    p_value: float | None


def compute_dispatch_kpis(world: TrafficWorld) -> DispatchKPIs:
    """Compute canonical and extended dispatch KPIs from authoritative TrafficWorld state."""
    passengers = list(world.passengers.values())
    rejected_cnt = len(world.rejected_calls)
    total_calls = len(passengers) + rejected_cnt
    dt = float(world.clock.tick_duration_s)

    completed_cnt = sum(1 for p in passengers if p.status == PassengerStatus.COMPLETED)
    boarded = [
        p for p in passengers if p.status in (PassengerStatus.ONBOARD, PassengerStatus.COMPLETED)
    ]
    abandoned_cnt = sum(1 for p in passengers if p.status == PassengerStatus.CANCELLED)
    unserved_end_cnt = sum(
        1 for p in passengers if p.status in (PassengerStatus.WAITING, PassengerStatus.ASSIGNED)
    )

    unserved_total = rejected_cnt + abandoned_cnt + unserved_end_cnt
    unserved_rate: float | None = None if total_calls == 0 else float(unserved_total / total_calls)

    # Dispatch / assignment latency (requested -> assigned)
    dispatch_times = [
        float((p.assigned_tick - p.requested_tick) * dt)
        for p in passengers
        if p.assigned_tick is not None
    ]
    mean_dispatch_time_s: float | None = (
        float(np.mean(dispatch_times)) if dispatch_times else None
    )
    p95_dispatch_time_s: float | None = (
        float(np.percentile(dispatch_times, 95)) if dispatch_times else None
    )

    # Passenger wait time (requested -> pickup)
    wait_values = [float(p.wait_s) for p in boarded]
    mean_wait_s: float | None = float(np.mean(wait_values)) if wait_values else None
    p95_wait_s: float | None = float(np.percentile(wait_values, 95)) if wait_values else None
    p99_wait_s: float | None = float(np.percentile(wait_values, 99)) if wait_values else None
    wait_cap_s: int | None = (
        max(int(p.call_record.max_wait_s) for p in passengers) if passengers else None
    )

    # Passenger-to-dispatched-taxi pickup distance
    pickup_dists = [
        float(p.pickup_distance_m) for p in passengers if p.pickup_distance_m is not None
    ]
    mean_pickup_distance_m: float | None = (
        float(np.mean(pickup_dists)) if pickup_dists else None
    )
    p95_pickup_distance_m: float | None = (
        float(np.percentile(pickup_dists, 95)) if pickup_dists else None
    )

    # Zone shortage = unserved/abandoned/rejected calls originating in each zone
    zone_shortage: dict[str, int] = {zid: 0 for zid in ZONE_IDS}
    for p in passengers:
        if p.status != PassengerStatus.COMPLETED and p.status != PassengerStatus.ONBOARD:
            zone_shortage[p.call_record.origin_zone_id] += 1
    zone_shortage_std = float(np.std(list(zone_shortage.values()), ddof=0))

    # Taxi distances, utilization, and simulated driver net revenue
    taxis = sorted(
        [v for v in world.vehicles.values() if v.role == VehicleRole.TAXI],
        key=lambda v: v.vehicle_id,
    )
    empty_dist = sum(v.empty_distance_m for v in taxis)
    repo_empty_dist = sum(v.reposition_distance_m for v in taxis)
    occupied_dist = sum(v.occupied_distance_m for v in taxis)
    total_dist = sum(v.total_distance_m for v in taxis)
    empty_ratio: float | None = None if total_dist <= 0.0 else float(empty_dist / total_dist)

    total_taxi_ticks = sum(
        v.idle_ticks + v.to_pickup_ticks + v.occupied_ticks + v.repositioning_ticks for v in taxis
    )
    busy_ticks = sum(v.to_pickup_ticks + v.occupied_ticks for v in taxis)
    occ_ticks = sum(v.occupied_ticks for v in taxis)
    busy_util = float(busy_ticks / total_taxi_ticks) if total_taxi_ticks > 0 else 0.0
    occ_util = float(occ_ticks / total_taxi_ticks) if total_taxi_ticks > 0 else 0.0

    driver_net: dict[str, float] = {}
    for v in taxis:
        fuel_cost = (v.total_distance_m / 1000.0) * world.config.cost_per_km
        driver_net[v.vehicle_id] = float(v.fare_revenue + v.incentive_revenue - fuel_cost)
    rev_arr = np.array(list(driver_net.values()), dtype=np.float64)
    rev_mean = float(np.mean(rev_arr)) if rev_arr.size > 0 else 0.0
    rev_std = float(np.std(rev_arr, ddof=0)) if rev_arr.size > 0 else 0.0

    # Supply vs demand summaries over decision rounds
    if world._hud_rounds > 0:
        denom_zr = float(world._hud_rounds * len(ZONE_IDS))
        mean_demand_per_zone = float(world._hud_demand_sum / denom_zr)
        mean_supply_per_zone = float(world._hud_supply_sum / denom_zr)
        mean_pressure = float(world._hud_pressure_sum / denom_zr)
    else:
        mean_demand_per_zone = 0.0
        mean_supply_per_zone = 0.0
        mean_pressure = 0.0

    # Incentive economics and reposition efficiency
    payout_cnt = sum(1 for e in world.incentive_history if e.event_type == "paid")
    cancel_cnt = sum(1 for e in world.incentive_history if e.event_type == "cancelled")
    incentive_reserved = float(
        sum(e.amount for e in world.incentive_history if e.event_type == "accepted")
    )
    incentive_refunded = float(
        sum(e.amount for e in world.incentive_history if e.event_type == "cancelled")
    )
    incentive_cost = float(world.spent_budget)

    repo_acc = int(world.reposition_accepted_count)
    repo_rej = int(world.reposition_rejected_count)
    total_offers = repo_acc + repo_rej
    reposition_accept_rate: float | None = (
        None if total_offers == 0 else float(repo_acc / total_offers)
    )

    unresolved_pending = sum(
        1
        for v in taxis
        if v.status == TaxiStatus.REPOSITIONING or v.pending_reposition_target_zone is not None
    )
    repo_prod = int(world.reposition_productive_count)
    repo_wasted = int(world.reposition_wasted_count + unresolved_pending)
    wasted_reposition_rate: float | None = (
        None if repo_acc == 0 else float(min(repo_wasted, repo_acc) / repo_acc)
    )

    return DispatchKPIs(
        run_id=world.run_id,
        policy_name=world.policy_name,
        total_calls=total_calls,
        rejected_calls=rejected_cnt,
        completed_count=completed_cnt,
        completed_calls=completed_cnt,
        boarded_count=len(boarded),
        abandoned_count=abandoned_cnt,
        unserved_at_end_count=unserved_end_cnt,
        unserved_rate=unserved_rate,
        mean_dispatch_time_s=mean_dispatch_time_s,
        p95_dispatch_time_s=p95_dispatch_time_s,
        mean_wait_s=mean_wait_s,
        p95_wait_s=p95_wait_s,
        p99_wait_s=p99_wait_s,
        wait_cap_s=wait_cap_s,
        mean_pickup_distance_m=mean_pickup_distance_m,
        p95_pickup_distance_m=p95_pickup_distance_m,
        reposition_empty_distance_m=float(repo_empty_dist),
        empty_distance_m=float(empty_dist),
        occupied_distance_m=float(occupied_dist),
        total_taxi_distance_m=float(total_dist),
        empty_distance_ratio=empty_ratio,
        deadhead_ratio=empty_ratio,
        utilization=busy_util,
        busy_utilization=busy_util,
        occupied_utilization=occ_util,
        zone_shortage=zone_shortage,
        zone_shortage_std=zone_shortage_std,
        mean_demand_per_zone=mean_demand_per_zone,
        mean_supply_per_zone=mean_supply_per_zone,
        mean_pressure=mean_pressure,
        total_incentive_cost=incentive_cost,
        incentive_cost=incentive_cost,
        incentive_reserved=incentive_reserved,
        incentive_refunded=incentive_refunded,
        incentive_payout_count=payout_cnt,
        incentive_cancelled_count=cancel_cnt,
        reposition_accepted_count=repo_acc,
        reposition_rejected_count=repo_rej,
        reposition_productive_count=repo_prod,
        reposition_wasted_count=min(repo_wasted, repo_acc),
        reposition_accept_rate=reposition_accept_rate,
        wasted_reposition_rate=wasted_reposition_rate,
        driver_net_revenues=driver_net,
        driver_net_revenue_mean=rev_mean,
        driver_net_revenue_std=rev_std,
    )


def compute_cost_per_incremental_completed_ride(
    treatment: Sequence[DispatchKPIs],
    control: Sequence[DispatchKPIs],
) -> dict[str, float | int | None]:
    """Compute paired incentive ROI: incremental incentive cost per incremental completed ride."""
    if len(treatment) != len(control):
        raise ValueError(
            f"Paired sequences must match length: {len(treatment)} vs {len(control)}"
        )
    n_pairs = len(treatment)
    if n_pairs == 0:
        return {
            "n_pairs": 0,
            "incremental_incentive_cost_sum": 0.0,
            "incremental_completed_rides_sum": 0,
            "cost_per_incremental_completed_ride": None,
        }
    inc_cost = float(
        sum(t.incentive_cost - c.incentive_cost for t, c in zip(treatment, control, strict=True))
    )
    inc_rides = int(
        sum(t.completed_calls - c.completed_calls for t, c in zip(treatment, control, strict=True))
    )
    roi: float | None = float(inc_cost / inc_rides) if inc_rides > 0 else None
    return {
        "n_pairs": n_pairs,
        "incremental_incentive_cost_sum": inc_cost,
        "incremental_completed_rides_sum": inc_rides,
        "cost_per_incremental_completed_ride": roi,
    }


def paired_difference_ci(
    values_treatment: Sequence[float | None],
    values_control: Sequence[float | None],
    *,
    metric_name: str,
    confidence: float = 0.95,
) -> PairedComparisonResult:
    """Compute paired mean difference (treatment - control) and t-interval CI across seeds."""
    if len(values_treatment) != len(values_control):
        raise ValueError(
            f"Paired sequences must match length: {len(values_treatment)} vs {len(values_control)}"
        )
    diffs = [
        float(t) - float(c)
        for t, c in zip(values_treatment, values_control, strict=True)
        if t is not None and c is not None and math.isfinite(t) and math.isfinite(c)
    ]
    n = len(diffs)
    if n == 0:
        return PairedComparisonResult(
            metric_name=metric_name,
            n_pairs=0,
            mean_diff=0.0,
            std_diff=0.0,
            se_diff=0.0,
            ci_95_low=None,
            ci_95_high=None,
            p_value=None,
        )
    arr = np.asarray(diffs, dtype=np.float64)
    mean_d = float(np.mean(arr))
    if n == 1:
        return PairedComparisonResult(
            metric_name=metric_name,
            n_pairs=1,
            mean_diff=mean_d,
            std_diff=0.0,
            se_diff=0.0,
            ci_95_low=None,
            ci_95_high=None,
            p_value=None,
        )
    std_d = float(np.std(arr, ddof=1))
    se_d = float(std_d / math.sqrt(n))
    if se_d <= 1e-12:
        return PairedComparisonResult(
            metric_name=metric_name,
            n_pairs=n,
            mean_diff=mean_d,
            std_diff=0.0,
            se_diff=0.0,
            ci_95_low=mean_d,
            ci_95_high=mean_d,
            p_value=1.0 if abs(mean_d) <= 1e-12 else 0.0,
        )
    alpha = 1.0 - confidence
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    ci_low = mean_d - t_crit * se_d
    ci_high = mean_d + t_crit * se_d
    _, p_val = stats.ttest_1samp(arr, popmean=0.0)
    return PairedComparisonResult(
        metric_name=metric_name,
        n_pairs=n,
        mean_diff=mean_d,
        std_diff=std_d,
        se_diff=se_d,
        ci_95_low=float(ci_low),
        ci_95_high=float(ci_high),
        p_value=float(p_val),
    )
