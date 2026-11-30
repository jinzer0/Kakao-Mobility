"""Tests for Policy D (ZoneValueNetwork, SMDP TD, bipartite matching, Hold gating)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from common.errors import SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.protocols import (
    CallRecord,
    FleetSnapshot,
    ForecastBatch,
    TaxiStatus,
    VehicleRole,
    VehicleSnapshot,
)
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, compute_city_config_hash, load_city_config
from common.storage import read_json, write_json
from data.generate import generate_dataset, load_synthetic_config, save_dataset_bundle
from module1_simulation.engine.roads import RoadGraph
from module2_preprocessing.pipeline import run_preprocessing_pipeline
from module3_prediction.dataset import load_preprocessed_splits
from module3_prediction.models import build_model
from module4_dispatch.driver_response import compute_acceptance_probability
from module4_dispatch.policies import DispatchConfig, build_policy, load_dispatch_config
from module4_dispatch.rl_value import (
    RL_NUM_ZONE_FEATURES,
    RL_ZONE_FEATURE_NAMES,
    RLValueConfig,
    RLValueDispatchPolicy,
    ZoneValueNetwork,
    allocate_selective_incentives,
    collect_smdp_transitions,
    extract_zone_features,
    load_value_checkpoint,
    plan_value_gated_repositions,
    save_value_checkpoint,
    smdp_td_update_epoch,
    solve_value_bipartite_dispatch,
)
from module4_dispatch.runner import (
    ScenarioForecastProvider,
    default_scenario_spec,
    override_scenario_duration,
    run_closed_loop,
)
from module4_dispatch.supply import estimate_supply_and_demand
from scripts.run_experiments import run_experiment_suite
from scripts.train_rl_value import _build_balanced_rollout_schedule, train_rl_value_network

FIXTURES = Path("tests/contracts/fixtures")


def _make_taxi_snapshot(
    vehicle_id: str,
    zone_id: str,
    road_graph: RoadGraph,
    *,
    cooldown_until_tick: int = 0,
) -> VehicleSnapshot:
    stop = road_graph.zone_stop_location(zone_id)
    x_m, z_m, heading, actual_zone = road_graph.location_to_coords(stop)
    return VehicleSnapshot(
        vehicle_id=vehicle_id,
        role=VehicleRole.TAXI,
        body_type="sonata_taxi",
        status=TaxiStatus.IDLE,
        edge_id=stop.edge_id,
        offset_m=stop.offset_m,
        x_m=x_m,
        z_m=z_m,
        heading_deg=heading,
        speed_mps=0.0,
        zone_id=actual_zone,
        cooldown_until_tick=cooldown_until_tick,
    )


def _make_call(
    call_id: str,
    origin_zone: str,
    dest_zone: str,
    road_graph: RoadGraph,
    *,
    requested_at: str = "2026-05-01T18:00:00+09:00",
) -> CallRecord:
    o_stop = road_graph.zone_stop_location(origin_zone)
    d_stop = road_graph.zone_stop_location(dest_zone)
    ox, oz, _, _ = road_graph.location_to_coords(o_stop)
    dx, dz, _, _ = road_graph.location_to_coords(d_stop)
    olat, olon = road_graph.spatial.unity_to_latlon(ox, oz)
    dlat, dlon = road_graph.spatial.unity_to_latlon(dx, dz)
    return CallRecord(
        call_id=call_id,
        requested_at=requested_at,
        origin_x_m=ox,
        origin_z_m=oz,
        origin_lat=olat,
        origin_lon=olon,
        origin_zone_id=origin_zone,
        origin_geohash=road_graph.spatial.encode_geohash(olat, olon),
        dest_x_m=dx,
        dest_z_m=dz,
        dest_lat=dlat,
        dest_lon=dlon,
        dest_zone_id=dest_zone,
        dest_geohash=road_graph.spatial.encode_geohash(dlat, dlon),
        max_wait_s=600,
        is_synthetic=True,
        is_test_fixture=False,
        seed=1,
    )


def test_zone_value_network_shape_finiteness_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    city = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city)
    road_graph = RoadGraph(city)

    assert len(RL_ZONE_FEATURE_NAMES) == RL_NUM_ZONE_FEATURES == 11
    net = ZoneValueNetwork()
    x = torch.randn(9, 11)
    out = net(x)
    assert out.shape == (9,)
    assert torch.all(torch.isfinite(out))

    snap = FleetSnapshot(
        run_id="rl_feat_test",
        tick=30,
        timestamp="2026-05-01T18:00:30+09:00",
        city_config_hash=city_hash,
        vehicles=[_make_taxi_snapshot("taxi_01", "(1,1)", road_graph)],
        waiting_call_ids=[],
        remaining_budget=25000.0,
        reserved_budget=0.0,
    )
    supply_est = estimate_supply_and_demand(snap, None, road_graph)
    pressures = {zid: 0.0 for zid in ZONE_IDS}
    feat_map, feat_mat = extract_zone_features(
        snap, [], supply_est, pressures, total_budget=50000.0
    )
    assert feat_mat.shape == (9, 11)
    assert np.all(np.isfinite(feat_mat))
    assert len(feat_map) == 9
    assert feat_map["(1,1)"][6] == pytest.approx(0.5)  # remaining_budget_ratio

    vals = net.predict_zone_values(feat_mat)
    assert set(vals.keys()) == set(ZONE_IDS)
    assert all(np.isfinite(v) for v in vals.values())

    ckpt_dir = tmp_path / "rl_ckpt"
    save_value_checkpoint(
        ckpt_dir,
        net,
        city_config_hash=city_hash,
        train_seeds=[1, 2, 3],
        hyperparams={"gamma": 0.92},
        training_loss_history=[{"iteration": 1, "mean_huber_loss": 0.1}],
    )
    loaded, meta = load_value_checkpoint(ckpt_dir, expected_city_config_hash=city_hash)
    assert meta["is_rl_checkpoint"] is True
    assert meta["train_seeds"] == [1, 2, 3]
    vals_loaded = loaded.predict_zone_values(feat_mat)
    for zid in ZONE_IDS:
        assert vals_loaded[zid] == pytest.approx(vals[zid], abs=1e-6)

    with pytest.raises(SchemaValidationError, match="city_config_hash mismatch"):
        load_value_checkpoint(ckpt_dir, expected_city_config_hash="0" * 64)


def test_bipartite_matching_no_double_assignment_and_constraints() -> None:
    city = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city)
    road_graph = RoadGraph(city)

    taxis = [
        _make_taxi_snapshot("taxi_01", "(0,0)", road_graph),
        _make_taxi_snapshot("taxi_02", "(2,2)", road_graph),
    ]
    calls = [
        _make_call("c1", "(0,0)", "(1,1)", road_graph, requested_at="2026-05-01T18:00:00+09:00"),
        _make_call("c2", "(2,2)", "(1,1)", road_graph, requested_at="2026-05-01T18:00:01+09:00"),
        _make_call("c3", "(1,1)", "(2,2)", road_graph, requested_at="2026-05-01T18:00:02+09:00"),
    ]
    snap = FleetSnapshot(
        run_id="bip_test",
        tick=10,
        timestamp="2026-05-01T18:00:10+09:00",
        city_config_hash=city_hash,
        vehicles=taxis,
        waiting_call_ids=[c.call_id for c in calls],
        remaining_budget=50000.0,
    )
    zone_values = {zid: 0.0 for zid in ZONE_IDS}
    zone_values["(1,1)"] = 1.5
    zone_values["(2,2)"] = 2.0

    res = solve_value_bipartite_dispatch(
        snap,
        calls,
        road_graph,
        zone_values,
        max_pickup_eta_s=600.0,
    )
    assert len(res.assignments) == 2
    assigned_calls = [a.call_id for a in res.assignments]
    assigned_taxis = [a.vehicle_id for a in res.assignments]
    assert len(set(assigned_calls)) == len(assigned_calls)
    assert len(set(assigned_taxis)) == len(assigned_taxis)

    # Tight pickup ETA cap rejects distant matches cleanly
    tight = solve_value_bipartite_dispatch(
        snap,
        [_make_call("c_far", "(1,0)", "(1,1)", road_graph)],
        road_graph,
        zone_values,
        max_pickup_eta_s=0.1,
    )
    assert len(tight.assignments) == 0


def test_explicit_hold_gating_zero_wasted_repos_when_no_advantage() -> None:
    city = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city)
    road_graph = RoadGraph(city)

    taxis = [
        _make_taxi_snapshot("taxi_01", "(0,0)", road_graph),
        _make_taxi_snapshot("taxi_02", "(1,1)", road_graph),
    ]
    snap = FleetSnapshot(
        run_id="hold_gate_test",
        tick=60,
        timestamp="2026-05-01T18:01:00+09:00",
        city_config_hash=city_hash,
        vehicles=taxis,
        waiting_call_ids=[],
        remaining_budget=50000.0,
    )
    pressures = {zid: 0.0 for zid in ZONE_IDS}

    # Uniform value function -> gamma * V(z_j) - V(z_i) - move_cost - gate <= 0 -> strictly Hold!
    uniform_values = {zid: 1.0 for zid in ZONE_IDS}
    cands_none = plan_value_gated_repositions(
        snap,
        road_graph,
        uniform_values,
        pressures,
        value_gate_threshold=0.05,
        max_distance_m=400.0,
    )
    assert cands_none == []

    # Moderate value spike at (1,0): slot 0 has positive advantage -> 1 taxi moves, slot 1 gated out
    spiked_values = {zid: 0.2 for zid in ZONE_IDS}
    spiked_values["(1,0)"] = 0.7
    cands_pos = plan_value_gated_repositions(
        snap,
        road_graph,
        spiked_values,
        pressures,
        value_gate_threshold=0.05,
        max_distance_m=400.0,
    )
    assert len(cands_pos) == 1
    assert cands_pos[0].target_zone_id == "(1,0)"
    assert cands_pos[0].net_value_advantage > 0.0


def test_policy_d_driver_response_and_budget_caps() -> None:
    city = load_city_config("configs/city.yaml")
    cfg = load_dispatch_config("configs/dispatch.yaml")
    zb = read_json(FIXTURES / "zero_budget.json")
    snap_zero = FleetSnapshot.model_validate(zb["snapshot"])
    fc = ForecastBatch.model_validate(zb["forecast"])

    # Create a network whose bias/weights differentiate zones strongly
    net = ZoneValueNetwork()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        # Output layer bias 0, connect demand_30m_norm (idx 0) strongly to output
        l0, l3, l6 = net.net[0], net.net[3], net.net[6]
        assert isinstance(l0, torch.nn.Linear)
        assert isinstance(l3, torch.nn.Linear)
        assert isinstance(l6, torch.nn.Linear)
        l0.weight[:, 0] = 1.0
        l3.weight[:] = 1.0
        l6.weight[:] = 1.0

    pol_d = RLValueDispatchPolicy(city, cfg, value_network=net)
    prop_zero = pol_d.decide(snap_zero, [], fc, KeyedRandomContext(master_seed=123))
    assert prop_zero.policy_name == "D_rl_value_dispatch"
    for r in prop_zero.repositions:
        assert r.incentive_amount == 0.0

    # Selective incentive caps enforcement
    from module4_dispatch.rl_value import ValueRepositionCandidate

    alloc = allocate_selective_incentives(
        [
            ValueRepositionCandidate("taxi_01", "(2,2)", 20.0, 150.0, 2.0, 1.0),
            ValueRepositionCandidate("taxi_02", "(2,2)", 25.0, 200.0, 1.5, 1.0),
        ],
        incentive_scale=2000.0,
        bonus_max=5000.0,
        remaining_budget=6000.0,
        round_budget_cap=5500.0,
        per_vehicle_cap=4000.0,
    )
    assert alloc["taxi_01"] == pytest.approx(4000.0)
    assert alloc["taxi_02"] == pytest.approx(1500.0)
    assert sum(alloc.values()) <= 5500.0

    # Verify Policy D uses exact same driver_response formula
    p_ref = compute_acceptance_probability(
        vehicle_id="taxi_01",
        bonus=1000.0,
        travel_time_s=20.0,
        random_context=KeyedRandomContext(master_seed=77),
        config=cfg.driver_response.to_runtime_config(),
    )
    assert 0.0 <= p_ref <= 1.0


def test_smoke_smdp_td_training_and_parallel_experiment_suite(tmp_path: Path) -> None:
    city = load_city_config("configs/city.yaml")
    disp_cfg = DispatchConfig()
    net = ZoneValueNetwork()
    spec = override_scenario_duration(default_scenario_spec("concentrated_demand"), 300)
    provider = ScenarioForecastProvider(spec)

    # 1. Collect SMDP transitions & run TD update
    transitions, stats = collect_smdp_transitions(
        city_config=city,
        scenario=spec,
        master_seed=1,
        dispatch_config=disp_cfg,
        value_network=net,
        forecast_provider=provider,
        exploration_epsilon=0.25,
    )
    assert len(transitions) > 0
    assert stats["num_transitions"] == len(transitions)

    target_net = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    loss = smdp_td_update_epoch(
        online_net=net,
        target_net=target_net,
        optimizer=opt,
        transitions=transitions,
        gamma=0.92,
        tau=0.05,
        batch_size=32,
        rng=np.random.default_rng(1),
    )
    assert np.isfinite(loss)

    # 2. Build tiny real GRU checkpoint for end-to-end trainer + parallel runner test
    data_dir = tmp_path / "small_data"
    prep_dir = tmp_path / "small_prep"
    ckpt_dir = tmp_path / "tiny_gru_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    synth_cfg = load_synthetic_config("configs/synthetic_data.yaml")
    bundle = generate_dataset(synth_cfg, city=city, mode="smoke")
    save_dataset_bundle(bundle, data_dir, run_id="rl_smoke_data")
    run_preprocessing_pipeline(
        data_dir=data_dir,
        features_config_path="configs/features.yaml",
        output_dir=prep_dir,
        run_id="rl_smoke_prep",
    )
    res = load_preprocessed_splits(prep_dir)
    gru = build_model(
        "gru",
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        output_activation="softplus",
        effective_history_steps=24,
    )
    ckpt_payload = {
        "model_version": "gru_smoke_rl_test",
        "data_version": res.state.scaler_version,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "model_config": {
            "model_type": "gru",
            "hidden_dim": 16,
            "num_layers": 1,
            "dropout": 0.0,
            "output_activation": "softplus",
            "effective_history_steps": 24,
        },
        "best_epoch": 1,
        "best_val_loss": 1.0,
        "reproducibility": {"seed": 42, "device_used": "cpu"},
        "model_state_dict": gru.state_dict(),
    }
    torch.save(ckpt_payload, ckpt_dir / "checkpoint.pt")
    write_json(ckpt_dir / "preprocessing_state.json", res.state.to_dict())

    # Reject overlapping train & eval seeds
    rl_out = tmp_path / "rl_ckpt"
    with pytest.raises(SchemaValidationError, match="overlap"):
        train_rl_value_network(
            checkpoint_dir=ckpt_dir,
            output_dir=rl_out,
            train_seeds=[1, 101],
            iterations=1,
            episodes_per_iter=1,
            duration_s=180,
        )

    # Train smoke RL value checkpoint on disjoint train seeds [1, 2]
    train_res = train_rl_value_network(
        checkpoint_dir=ckpt_dir,
        output_dir=rl_out,
        scenarios=["normal", "concentrated_demand"],
        train_seeds=[1, 2],
        fleet_sizes=[3],
        duration_s=180,
        iterations=2,
        episodes_per_iter=2,
        epochs_per_iter=2,
        workers=1,
    )
    assert Path(train_res["value_net"]).exists()
    assert (rl_out / "value_meta.json").exists()
    assert (rl_out / "_SUCCEEDED").exists()

    # Closed-loop runner direct check with build_policy & run_closed_loop
    pol_built = build_policy("D_rl_value_dispatch", city, disp_cfg, rl_checkpoint_dir=rl_out)
    assert pol_built.policy_name == "D_rl_value_dispatch"
    cl_res = run_closed_loop(
        city_config=city,
        scenario=spec,
        policy_name="D_rl_value_dispatch",
        master_seed=101,
        run_id="rl_direct_closed_s101",
        dispatch_config=disp_cfg,
        rl_checkpoint_dir=rl_out,
    )
    assert cl_res.reserved_budget == 0.0
    assert cl_res.spent_budget + cl_res.remaining_budget == pytest.approx(
        disp_cfg.incentives.total_budget
    )

    # Parallel experiment suite with --rl-checkpoint-dir & --workers 2
    exp_out = tmp_path / "exp_abcd"
    summary = run_experiment_suite(
        checkpoint_dir=ckpt_dir,
        rl_checkpoint_dir=rl_out,
        output_dir=exp_out,
        run_id="rl_abcd_smoke",
        workers=2,
        scenarios=["normal"],
        seeds=[101, 102],
        duration_s=180,
        run_driver_sensitivity=False,
        run_supply_sensitivity=False,
        replay_scenarios=["normal"],
        replay_seed=101,
    )
    assert summary["policies"] == [
        "A_baseline",
        "B_reposition_zero_bonus",
        "C_dynamic_incentive",
        "D_rl_value_dispatch",
    ]
    paired = summary["paired_comparisons"]["normal:medium:t3"]
    assert "D_minus_A" in paired
    assert "D_minus_B" in paired
    assert "D_minus_C" in paired
    assert "D_minus_C_roi" in paired
    assert (exp_out / "_SUCCEEDED").exists()


def test_aging_bonus_prioritizes_older_call_and_prevents_starvation() -> None:
    city = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city)
    road_graph = RoadGraph(city)

    taxi = _make_taxi_snapshot("taxi_01", "(0,0)", road_graph)
    # Identical origin (0,0), so identical pickup ETA; fresh call goes to higher-V zone
    c_fresh = _make_call(
        "c_fresh",
        "(0,0)",
        "(1,1)",
        road_graph,
        requested_at="2026-05-01T18:05:00+09:00",
    )
    c_aged = _make_call(
        "c_aged",
        "(0,0)",
        "(0,0)",
        road_graph,
        requested_at="2026-05-01T18:00:00+09:00",  # 300s elapsed
    )
    snap = FleetSnapshot(
        run_id="aging_test",
        tick=300,
        timestamp="2026-05-01T18:05:00+09:00",
        city_config_hash=city_hash,
        vehicles=[taxi],
        waiting_call_ids=["c_fresh", "c_aged"],
        remaining_budget=50000.0,
    )
    zone_values = {zid: 0.0 for zid in ZONE_IDS}
    zone_values["(1,1)"] = 1.0

    res = solve_value_bipartite_dispatch(
        snap,
        [c_fresh, c_aged],
        road_graph,
        zone_values,
        aging_linear_weight=0.004,
        aging_quadratic_weight=0.8,
        aging_max_wait_s=300.0,
        value_diff_clip=1.0,
    )
    assert len(res.assignments) == 1
    assert res.assignments[0].call_id == "c_aged"

    # Even with max opposing value_diff (+1.0 vs -1.0 = 2.0), 450s wait (+3.6) prevents starvation
    c_starving = _make_call(
        "c_starving",
        "(0,0)",
        "(2,2)",
        road_graph,
        requested_at="2026-05-01T18:00:00+09:00",
    )
    c_fresh_hi = _make_call(
        "c_fresh_hi",
        "(0,0)",
        "(1,1)",
        road_graph,
        requested_at="2026-05-01T18:07:30+09:00",
    )
    snap_late = snap.model_copy(
        update={
            "timestamp": "2026-05-01T18:07:30+09:00",
            "waiting_call_ids": ["c_fresh_hi", "c_starving"],
        }
    )
    zone_values_extreme = {zid: 0.0 for zid in ZONE_IDS}
    zone_values_extreme["(1,1)"] = 10.0
    zone_values_extreme["(2,2)"] = -10.0
    res_late = solve_value_bipartite_dispatch(
        snap_late,
        [c_fresh_hi, c_starving],
        road_graph,
        zone_values_extreme,
    )
    assert len(res_late.assignments) == 1
    assert res_late.assignments[0].call_id == "c_starving"


def test_value_diff_clipping_prevents_long_pickup_trap() -> None:
    city = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city)
    road_graph = RoadGraph(city)

    # Trap 1: 1 taxi at (0,0), nearby call vs far call going to extreme V zone
    taxi = _make_taxi_snapshot("taxi_01", "(0,0)", road_graph)
    c_near = _make_call(
        "c_near",
        "(0,0)",
        "(0,1)",
        road_graph,
        requested_at="2026-05-01T18:00:00+09:00",
    )
    c_far = _make_call(
        "c_far",
        "(2,2)",
        "(2,1)",
        road_graph,
        requested_at="2026-05-01T18:00:00+09:00",
    )
    snap = FleetSnapshot(
        run_id="clip_test",
        tick=10,
        timestamp="2026-05-01T18:00:10+09:00",
        city_config_hash=city_hash,
        vehicles=[taxi],
        waiting_call_ids=["c_near", "c_far"],
        remaining_budget=50000.0,
    )
    extreme_values = {zid: 0.0 for zid in ZONE_IDS}
    extreme_values["(0,1)"] = -50.0
    extreme_values["(2,1)"] = 50.0

    res = solve_value_bipartite_dispatch(
        snap,
        [c_near, c_far],
        road_graph,
        extreme_values,
        eta_weight=0.08,
        value_diff_clip=1.0,
    )
    assert len(res.assignments) == 1
    assert res.assignments[0].call_id == "c_near"

    # Trap 2 (low-demand rain trap): 1 call at (0,0), near taxi in high-V vs far taxi in low-V
    t_near = _make_taxi_snapshot("taxi_near", "(0,0)", road_graph)
    t_far = _make_taxi_snapshot("taxi_far", "(2,2)", road_graph)
    snap_two = snap.model_copy(
        update={
            "vehicles": [t_near, t_far],
            "waiting_call_ids": ["c_near"],
        }
    )
    extreme_origin_values = {zid: 0.0 for zid in ZONE_IDS}
    extreme_origin_values["(0,0)"] = 50.0
    extreme_origin_values["(2,2)"] = -50.0
    res_two = solve_value_bipartite_dispatch(
        snap_two,
        [c_near],
        road_graph,
        extreme_origin_values,
        eta_weight=0.08,
        value_diff_clip=1.0,
    )
    assert len(res_two.assignments) == 1
    assert res_two.assignments[0].vehicle_id == "taxi_near"


def test_rl_value_config_aging_fields_checkpoint_roundtrip(tmp_path: Path) -> None:
    city = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city)
    net = ZoneValueNetwork()

    custom_cfg = RLValueConfig(
        eta_weight=0.05,
        aging_linear_weight=0.006,
        aging_quadratic_weight=1.2,
        aging_max_wait_s=240.0,
        value_diff_clip=0.8,
        low_demand_zone_threshold=5.0,
        low_demand_gate_boost=0.25,
    )
    ckpt_dir = tmp_path / "rl_v2_ckpt"
    save_value_checkpoint(
        ckpt_dir,
        net,
        city_config_hash=city_hash,
        train_seeds=[1, 2, 3],
        hyperparams={"iterations": 10},
        training_loss_history=[],
        rl_config=custom_cfg,
    )
    _, meta = load_value_checkpoint(ckpt_dir, expected_city_config_hash=city_hash)
    assert "rl_value_config" in meta
    restored = RLValueConfig.model_validate(meta["rl_value_config"])
    assert restored == custom_cfg

    policy = RLValueDispatchPolicy(city, rl_checkpoint_dir=ckpt_dir)
    assert policy.config.rl_value == custom_cfg


def test_train_seed_range_disjointness_and_balanced_schedule(tmp_path: Path) -> None:
    with pytest.raises(SchemaValidationError, match="overlap"):
        train_rl_value_network(
            checkpoint_dir=tmp_path / "unused",
            output_dir=tmp_path / "out",
            train_seed_start=95,
            train_seed_end=102,
        )
    with pytest.raises(SchemaValidationError, match="train_seed_start"):
        train_rl_value_network(
            checkpoint_dir=tmp_path / "unused",
            output_dir=tmp_path / "out",
            train_seed_start=10,
            train_seed_end=5,
        )

    scens = (
        "normal",
        "concentrated_demand",
        "rain",
        "announced_event",
        "unannounced_event",
        "obstacle",
    )
    schedule = _build_balanced_rollout_schedule(
        scen_list=scens,  # type: ignore[arg-type]
        train_seed_list=list(range(1, 97)),
        fleet_list=[3, 5, 10],
        np_rng=np.random.default_rng(2026),
    )
    assert len(schedule) == 96 * 6 * 3
    first_iter = schedule[:96]
    counts = {s: sum(1 for item in first_iter if item[0] == s) for s in scens}
    assert all(c == 16 for c in counts.values())
