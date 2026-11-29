"""Dispatch KPI computation (wait times with abandonment reporting, utilization, paired CIs)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from common.protocols import PassengerStatus, VehicleRole
from common.spatial import ZONE_IDS
from module1_simulation.engine.world import TrafficWorld


@dataclass(frozen=True)
class DispatchKPIs:
    """Complete operational and fairness metrics for a simulation run (V09-V12)."""

    run_id: str
    policy_name: str
    total_calls: int
    rejected_calls: int
    completed_count: int
    boarded_count: int
    abandoned_count: int
    unserved_at_end_count: int
    unserved_rate: float | None
    mean_wait_s: float | None
    p95_wait_s: float | None
    wait_cap_s: int | None
    empty_distance_m: float
    occupied_distance_m: float
    total_taxi_distance_m: float
    empty_distance_ratio: float | None
    busy_utilization: float
    occupied_utilization: float
    zone_shortage: dict[str, int]
    total_incentive_cost: float
    incentive_payout_count: int
    incentive_cancelled_count: int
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
    """Compute canonical dispatch KPIs directly from authoritative TrafficWorld state."""
    passengers = list(world.passengers.values())
    rejected_cnt = len(world.rejected_calls)
    total_calls = len(passengers) + rejected_cnt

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

    wait_values = [float(p.wait_s) for p in boarded]
    mean_wait_s: float | None = float(np.mean(wait_values)) if wait_values else None
    p95_wait_s: float | None = float(np.percentile(wait_values, 95)) if wait_values else None
    wait_cap_s: int | None = (
        max(int(p.call_record.max_wait_s) for p in passengers) if passengers else None
    )

    # Zone shortage = unserved/abandoned/rejected calls originating in each zone
    zone_shortage: dict[str, int] = {zid: 0 for zid in ZONE_IDS}
    for p in passengers:
        if p.status != PassengerStatus.COMPLETED and p.status != PassengerStatus.ONBOARD:
            zone_shortage[p.call_record.origin_zone_id] += 1

    # Taxi distances, utilization, and simulated driver net revenue
    taxis = sorted(
        [v for v in world.vehicles.values() if v.role == VehicleRole.TAXI],
        key=lambda v: v.vehicle_id,
    )
    empty_dist = sum(v.empty_distance_m for v in taxis)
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

    payout_cnt = sum(1 for e in world.incentive_history if e.event_type == "paid")
    cancel_cnt = sum(1 for e in world.incentive_history if e.event_type == "cancelled")

    return DispatchKPIs(
        run_id=world.run_id,
        policy_name=world.policy_name,
        total_calls=total_calls,
        rejected_calls=rejected_cnt,
        completed_count=completed_cnt,
        boarded_count=len(boarded),
        abandoned_count=abandoned_cnt,
        unserved_at_end_count=unserved_end_cnt,
        unserved_rate=unserved_rate,
        mean_wait_s=mean_wait_s,
        p95_wait_s=p95_wait_s,
        wait_cap_s=wait_cap_s,
        empty_distance_m=float(empty_dist),
        occupied_distance_m=float(occupied_dist),
        total_taxi_distance_m=float(total_dist),
        empty_distance_ratio=empty_ratio,
        busy_utilization=busy_util,
        occupied_utilization=occ_util,
        zone_shortage=zone_shortage,
        total_incentive_cost=float(world.spent_budget),
        incentive_payout_count=payout_cnt,
        incentive_cancelled_count=cancel_cnt,
        driver_net_revenues=driver_net,
        driver_net_revenue_mean=rev_mean,
        driver_net_revenue_std=rev_std,
    )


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
