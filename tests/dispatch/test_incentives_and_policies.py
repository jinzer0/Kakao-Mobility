"""Tests for imbalance, incentive caps/refunds, Policy B vs C fairness, and scenarios (V10-V12)."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.errors import BudgetExceededError
from common.protocols import (
    FleetSnapshot,
    ForecastBatch,
    PolicyProposal,
    RepositionProposal,
    TaxiStatus,
    VehicleRole,
)
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, load_city_config
from common.storage import read_json
from module1_simulation.engine.vehicles import VehicleState
from module1_simulation.engine.world import TrafficWorld
from module4_dispatch.driver_response import DriverResponseConfig, compute_acceptance_probability
from module4_dispatch.imbalance import compute_zone_pressure
from module4_dispatch.incentives import (
    IncentiveBudgetLedger,
    allocate_round_incentives,
    compute_zone_incentives,
)
from module4_dispatch.metrics import (
    compute_cost_per_incremental_completed_ride,
    paired_difference_ci,
)
from module4_dispatch.policies import (
    DispatchConfig,
    DynamicIncentivePolicy,
    PredictiveRepositionZeroBonusPolicy,
    load_dispatch_config,
)
from module4_dispatch.reposition import RepositionCandidate
from module4_dispatch.runner import (
    default_scenario_spec,
    generate_scenario_calls,
    override_scenario_duration,
    run_closed_loop,
)

FIXTURES = Path("tests/contracts/fixtures")


def test_hand_calculated_imbalance_and_incentive_caps() -> None:
    demand = {zid: 0.0 for zid in ZONE_IDS}
    capacity = {zid: 0.0 for zid in ZONE_IDS}
    demand["(0,0)"] = 6.0
    capacity["(0,0)"] = 2.0
    demand["(2,2)"] = 54.0
    capacity["(2,2)"] = 2.0

    pressures = compute_zone_pressure(demand, capacity, smoothing_c=1.0)
    assert pressures["(0,0)"] == pytest.approx((6.0 - 2.0) / 3.0)
    assert pressures["(2,2)"] == pytest.approx((54.0 - 2.0) / 3.0)
    assert pressures["(1,1)"] == 0.0

    # Clipping at bonus_max=5000.0 and alpha=500.0
    bonuses = compute_zone_incentives(
        pressures, alpha=500.0, bonus_max=5000.0, remaining_budget=20000.0
    )
    assert bonuses["(0,0)"] == pytest.approx(500.0 * (4.0 / 3.0))
    assert bonuses["(2,2)"] == pytest.approx(5000.0)
    assert bonuses["(1,1)"] == 0.0

    # Zero budget -> all bonuses strictly 0.0
    zero_bonuses = compute_zone_incentives(
        pressures, alpha=500.0, bonus_max=5000.0, remaining_budget=0.0
    )
    assert all(val == 0.0 for val in zero_bonuses.values())

    # Round cap & per-vehicle cap enforcement
    cands = [
        RepositionCandidate("taxi_01", "(2,2)", 20.0, 200.0, 17.3, 2.0, 1.6),
        RepositionCandidate("taxi_02", "(2,2)", 25.0, 250.0, 17.3, 2.0, 1.5),
    ]
    alloc = allocate_round_incentives(
        cands,
        bonuses,
        remaining_budget=7000.0,
        round_budget_cap=6000.0,
        per_vehicle_cap=4000.0,
    )
    assert alloc["taxi_01"] == pytest.approx(4000.0)
    assert alloc["taxi_02"] == pytest.approx(2000.0)
    assert sum(alloc.values()) <= 6000.0


def test_zero_budget_fixture_and_budget_ledger_no_double_payout() -> None:
    city = load_city_config("configs/city.yaml")
    zb = read_json(FIXTURES / "zero_budget.json")
    snap = FleetSnapshot.model_validate(zb["snapshot"])
    fc = ForecastBatch.model_validate(zb["forecast"])

    policy_c = DynamicIncentivePolicy(city, load_dispatch_config("configs/dispatch.yaml"))
    proposal = policy_c.decide(snap, [], fc, KeyedRandomContext(master_seed=123))
    assert max(proposal.zone_incentive.values()) == zb["expected_max_incentive_amount"]
    for repo in proposal.repositions:
        assert repo.incentive_amount == 0.0

    # Ledger double-payout, cancel refund, and budget overrun checks
    ledger = IncentiveBudgetLedger(total_budget=1000.0)
    ledger.reserve("r1", "taxi_01", "(2,2)", 600.0)
    assert ledger.remaining_budget == pytest.approx(400.0)
    assert ledger.reserved_budget == pytest.approx(600.0)

    with pytest.raises(BudgetExceededError):
        ledger.reserve("r2", "taxi_02", "(2,2)", 500.0)

    paid = ledger.payout("r1")
    assert paid == pytest.approx(600.0)
    assert ledger.spent_budget == pytest.approx(600.0)
    assert ledger.reserved_budget == pytest.approx(0.0)
    with pytest.raises(BudgetExceededError):
        ledger.payout("r1")

    ledger.reserve("r3", "taxi_02", "(1,1)", 300.0)
    ledger.cancel("r3")
    assert ledger.remaining_budget == pytest.approx(400.0)
    assert ledger.reserved_budget == pytest.approx(0.0)


def test_engine_incentive_reserve_payout_and_cancel_refund() -> None:
    city = load_city_config("configs/city.yaml")
    # Place taxi_01 on E_N2_1_to_N2_2 at offset 10m heading to S_2_2 (E_N2_2_to_N2_3, offset 50m)
    taxi = VehicleState(
        vehicle_id="taxi_01",
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        edge_id="E_N2_1_to_N2_2",
        offset_m=10.0,
        status=TaxiStatus.IDLE,
    )
    world = TrafficWorld(
        city_config=city,
        run_id="inc_payout_test",
        start_time="2026-05-01T18:00:00+09:00",
        total_budget=10000.0,
        vehicles=[taxi],
    )
    snap0 = world.advance_to(0)
    world.apply(
        PolicyProposal(
            policy_name="C_dynamic_incentive",
            tick=0,
            timestamp=snap0.timestamp,
            repositions=[
                RepositionProposal(
                    vehicle_id="taxi_01", target_zone_id="(2,2)", incentive_amount=2500.0
                )
            ],
        )
    )
    assert world.remaining_budget == pytest.approx(7500.0)
    assert world.reserved_budget == pytest.approx(2500.0)
    assert world.spent_budget == pytest.approx(0.0)

    # Advance enough ticks for taxi_01 to arrive at (2,2) zone stop (~140m / 13.89 + signal wait)
    world.advance_to(80)
    assert world.vehicles["taxi_01"].status == TaxiStatus.IDLE
    assert world.reserved_budget == pytest.approx(0.0)
    assert world.spent_budget == pytest.approx(2500.0)
    assert world.vehicles["taxi_01"].incentive_revenue == pytest.approx(2500.0)
    assert sum(1 for e in world.incentive_history if e.event_type == "paid") == 1

    # Now test cancellation refund when simulation ends mid-reposition
    world2 = TrafficWorld(
        city_config=city,
        run_id="inc_refund_test",
        start_time="2026-05-01T18:00:00+09:00",
        total_budget=10000.0,
        vehicles=[
            VehicleState(
                vehicle_id="taxi_01",
                role=VehicleRole.TAXI,
                body_type="sonata_taxi",
                edge_id="E_N0_0_to_N0_1",
                offset_m=10.0,
                status=TaxiStatus.IDLE,
            )
        ],
    )
    s0 = world2.advance_to(0)
    world2.apply(
        PolicyProposal(
            policy_name="C_dynamic_incentive",
            tick=0,
            timestamp=s0.timestamp,
            repositions=[
                RepositionProposal(
                    vehicle_id="taxi_01", target_zone_id="(2,2)", incentive_amount=3000.0
                )
            ],
        )
    )
    world2.advance_to(2)
    world2.mark_succeeded()  # settles unsettled reservations
    assert world2.reserved_budget == pytest.approx(0.0)
    assert world2.spent_budget == pytest.approx(0.0)
    assert world2.remaining_budget == pytest.approx(10000.0)

    # Applying incentive > remaining budget raises BudgetExceededError
    with pytest.raises(BudgetExceededError):
        world2.apply(
            PolicyProposal(
                policy_name="C_dynamic_incentive",
                tick=2,
                timestamp=world2.snapshot().timestamp,
                repositions=[
                    RepositionProposal(
                        vehicle_id="taxi_01",
                        target_zone_id="(2,2)",
                        incentive_amount=50000.0,
                    )
                ],
            )
        )


def test_policy_b_and_c_share_exact_driver_response_function() -> None:
    city = load_city_config("configs/city.yaml")
    cfg = load_dispatch_config("configs/dispatch.yaml")
    zb = read_json(FIXTURES / "zero_budget.json")
    snap = FleetSnapshot.model_validate(zb["snapshot"])
    fc = ForecastBatch.model_validate(zb["forecast"])

    # With sensitivity="none", bonus has 0 effect -> B and C produce identical repositions
    cfg_none = cfg.model_copy(
        update={
            "driver_response": cfg.driver_response.model_copy(
                update={"sensitivity": "none", "base_logit": 5.0}
            )
        }
    )
    snap_funded = snap.model_copy(update={"remaining_budget": 50000.0})
    pol_b = PredictiveRepositionZeroBonusPolicy(city, cfg_none)
    pol_c = DynamicIncentivePolicy(city, cfg_none)

    prop_b = pol_b.decide(snap_funded, [], fc, KeyedRandomContext(master_seed=7))
    prop_c = pol_c.decide(snap_funded, [], fc, KeyedRandomContext(master_seed=7))
    assert [(r.vehicle_id, r.target_zone_id) for r in prop_b.repositions] == [
        (r.vehicle_id, r.target_zone_id) for r in prop_c.repositions
    ]

    # Monotonic acceptance probability with positive bonus under sensitivity="medium"
    ctx = KeyedRandomContext(master_seed=7)
    p0 = compute_acceptance_probability(
        vehicle_id="taxi_01",
        bonus=0.0,
        travel_time_s=30.0,
        random_context=ctx,
        config=DriverResponseConfig(sensitivity="medium"),
    )
    p_pos = compute_acceptance_probability(
        vehicle_id="taxi_01",
        bonus=2500.0,
        travel_time_s=30.0,
        random_context=ctx,
        config=DriverResponseConfig(sensitivity="medium"),
    )
    assert p_pos > p0


def test_all_six_scenarios_closed_loop_and_paired_ci(tmp_path: Path) -> None:
    city = load_city_config("configs/city.yaml")
    cfg = DispatchConfig()
    scen_names = [
        "normal",
        "concentrated_demand",
        "rain",
        "announced_event",
        "unannounced_event",
        "obstacle",
    ]
    for s_name in scen_names:
        spec = override_scenario_duration(default_scenario_spec(s_name), 300)  # type: ignore[arg-type]
        calls = generate_scenario_calls(city, spec, master_seed=101)
        res_a = run_closed_loop(
            city_config=city,
            scenario=spec,
            policy_name="A_baseline",
            master_seed=101,
            run_id=f"{s_name}_a",
            dispatch_config=cfg,
            calls=calls,
        )
        res_b = run_closed_loop(
            city_config=city,
            scenario=spec,
            policy_name="B_reposition_zero_bonus",
            master_seed=101,
            run_id=f"{s_name}_b",
            dispatch_config=cfg,
            calls=calls,
        )
        res_c = run_closed_loop(
            city_config=city,
            scenario=spec,
            policy_name="C_dynamic_incentive",
            master_seed=101,
            run_id=f"{s_name}_c",
            dispatch_config=cfg,
            calls=calls,
            replay_output_path=tmp_path / f"{s_name}_c.jsonl",
        )
        assert res_a.kpis.total_calls == res_b.kpis.total_calls == res_c.kpis.total_calls
        assert res_c.reserved_budget == 0.0
        assert res_c.spent_budget + res_c.remaining_budget == pytest.approx(
            cfg.incentives.total_budget
        )

    # Paired CI utility sanity check
    ci = paired_difference_ci([10.0, 12.0, 11.0], [15.0, 16.0, 14.0], metric_name="mean_wait_s")
    assert ci.n_pairs == 3
    assert ci.mean_diff == pytest.approx(-4.0)
    assert ci.ci_95_high is not None and ci.ci_95_high < 0.0


def test_extended_dispatch_kpis_and_roi_accounting() -> None:
    city = load_city_config("configs/city.yaml")
    cfg = DispatchConfig()
    spec = override_scenario_duration(default_scenario_spec("concentrated_demand"), 600)
    calls = generate_scenario_calls(city, spec, master_seed=101)

    res_b = run_closed_loop(
        city_config=city,
        scenario=spec,
        policy_name="B_reposition_zero_bonus",
        master_seed=101,
        run_id="ext_kpi_b",
        dispatch_config=cfg,
        calls=calls,
    )
    res_c = run_closed_loop(
        city_config=city,
        scenario=spec,
        policy_name="C_dynamic_incentive",
        master_seed=101,
        run_id="ext_kpi_c",
        dispatch_config=cfg,
        calls=calls,
    )

    for res in (res_b, res_c):
        k = res.kpis
        assert k.completed_calls == k.completed_count
        assert k.utilization == pytest.approx(k.busy_utilization)
        assert k.deadhead_ratio == k.empty_distance_ratio
        assert k.incentive_cost == pytest.approx(k.total_incentive_cost)
        assert k.incentive_reserved == pytest.approx(k.incentive_cost + k.incentive_refunded)
        assert (
            k.reposition_productive_count + k.reposition_wasted_count
            == k.reposition_accepted_count
        )
        assert k.reposition_empty_distance_m >= 0.0
        assert k.reposition_empty_distance_m <= k.empty_distance_m + 1e-6
        assert k.mean_demand_per_zone >= 0.0
        assert k.mean_supply_per_zone >= 0.0
        assert k.mean_pressure >= 0.0
        assert k.zone_shortage_std >= 0.0
        if k.boarded_count > 0:
            assert k.mean_dispatch_time_s is not None and k.mean_dispatch_time_s >= 0.0
            assert (
                k.p95_dispatch_time_s is not None
                and k.p95_dispatch_time_s >= k.mean_dispatch_time_s
            )
            assert (
                k.p99_wait_s is not None
                and k.p95_wait_s is not None
                and k.p99_wait_s >= k.p95_wait_s
            )
            assert k.mean_pickup_distance_m is not None and k.mean_pickup_distance_m >= 0.0
            assert (
                k.p95_pickup_distance_m is not None
                and k.p95_pickup_distance_m >= k.mean_pickup_distance_m
            )

    roi = compute_cost_per_incremental_completed_ride([res_c.kpis], [res_b.kpis])
    assert roi["n_pairs"] == 1
    assert roi["incremental_incentive_cost_sum"] == pytest.approx(
        res_c.kpis.incentive_cost - res_b.kpis.incentive_cost
    )
    assert roi["incremental_completed_rides_sum"] == (
        res_c.kpis.completed_calls - res_b.kpis.completed_calls
    )
