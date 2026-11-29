"""Contract tests for features, forecast/dispatch/engine protocols, RNG, replay, and G0 fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from common.errors import (
    CONTRACT_VERSION,
    DuplicateIdError,
    FutureLeakageError,
    InvalidLogError,
    NonFiniteValueError,
    SchemaValidationError,
)
from common.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_HASH,
    HISTORY_WINDOW_STEPS,
    MISSINGNESS_FLAG_FEATURES,
    NUM_FEATURES,
    validate_feature_tensor,
)
from common.metrics import compute_forecast_metrics
from common.protocols import (
    SAME_TIMESTAMP_ORDER,
    CallRecord,
    DispatchAssignment,
    FleetSnapshot,
    ForecastBatch,
    PolicyProposal,
    RepositionProposal,
    assert_no_future_leakage,
)
from common.replay import load_replay_log, write_replay_log
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, compute_city_config_hash, load_city_config
from common.storage import read_json, read_parquet

FIXTURES = Path("tests/contracts/fixtures")


def test_feature_schema_contract() -> None:
    assert NUM_FEATURES == 120
    assert len(FEATURE_NAMES) == 120
    assert len(set(FEATURE_NAMES)) == 120
    assert len(MISSINGNESS_FLAG_FEATURES) == 12  # 9 calls_missing + 3 global missing flags
    assert len(FEATURE_SCHEMA_HASH) == 64

    valid = np.zeros((2, HISTORY_WINDOW_STEPS, NUM_FEATURES), dtype=np.float32)
    out = validate_feature_tensor(valid, expected_batch_size=2)
    assert out.shape == (2, 24, 120)

    with pytest.raises(SchemaValidationError):
        validate_feature_tensor(np.zeros((2, 12, NUM_FEATURES), dtype=np.float32))
    with pytest.raises(SchemaValidationError):
        validate_feature_tensor(np.zeros((2, 24, NUM_FEATURES), dtype=np.float64))
    bad = valid.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(NonFiniteValueError):
        validate_feature_tensor(bad)


def test_forecast_batch_and_future_leakage() -> None:
    raw = read_json(FIXTURES / "forecast_sample.json")
    assert raw["is_test_fixture"] is True
    fc = ForecastBatch.model_validate(raw)
    assert fc.to_numpy().shape == (1, 6, 9)
    long_df = fc.to_long_frame()
    assert len(long_df) == 54
    assert list(long_df["zone_id"].iloc[:9]) == list(ZONE_IDS)

    # Parquet fixture matches JSON fixture
    pq_df = read_parquet(FIXTURES / "forecast_sample.parquet")
    assert len(pq_df) == 54
    assert bool(pq_df["is_test_fixture"].all())

    # Negative forecast rejected
    bad_raw = dict(raw)
    bad_preds = [[[0.0] * 9 for _ in range(6)]]
    bad_preds[0][0][0] = -0.1
    bad_raw["predictions"] = bad_preds
    with pytest.raises(SchemaValidationError):
        ForecastBatch.model_validate(bad_raw)

    # Future leakage check
    assert_no_future_leakage(
        "2026-05-01T18:00:00+09:00",
        ["2026-05-01T17:55:00+09:00", "2026-05-01T18:00:00+09:00"],
    )
    with pytest.raises(FutureLeakageError):
        assert_no_future_leakage(
            "2026-05-01T18:00:00+09:00",
            ["2026-05-01T18:00:01+09:00"],
        )


def test_policy_proposal_rejects_double_booking() -> None:
    assert SAME_TIMESTAMP_ORDER == (
        "call_release",
        "signal_and_movement",
        "observation_close",
        "forecast_issue",
        "policy_decide_and_apply",
    )

    with pytest.raises(DuplicateIdError):
        PolicyProposal(
            policy_name="C_dynamic_incentive",
            tick=10,
            timestamp="2026-05-01T18:00:10+09:00",
            assignments=[
                DispatchAssignment(call_id="c1", vehicle_id="taxi_01", estimated_pickup_s=12.0),
            ],
            repositions=[
                RepositionProposal(vehicle_id="taxi_01", target_zone_id="(2,2)"),
            ],
        )


def test_keyed_rng_order_independence() -> None:
    ctx_b = KeyedRandomContext(master_seed=2026)
    ctx_c = KeyedRandomContext(master_seed=2026)

    # Policy C draws an unrelated vehicle first; Policy B does not.
    _ = ctx_c.uniform(vehicle_id="taxi_99", decision_tick=300, event_type="driver_accept")
    u_b = ctx_b.uniform(vehicle_id="taxi_01", decision_tick=300, event_type="driver_accept")
    u_c = ctx_c.uniform(vehicle_id="taxi_01", decision_tick=300, event_type="driver_accept")
    assert u_b == u_c
    assert 0.0 <= u_b < 1.0

    # Different tick or event_type produces different draw
    u_other = ctx_b.uniform(vehicle_id="taxi_01", decision_tick=301, event_type="driver_accept")
    assert u_other != u_b


def test_replay_fixture_and_error_handling(tmp_path: Path) -> None:
    city_hash = compute_city_config_hash(load_city_config("configs/city.yaml"))
    header, frames = load_replay_log(
        FIXTURES / "replay_sample.jsonl",
        expected_city_config_hash=city_hash,
    )
    assert header.is_test_fixture is True
    assert header.contract_version == CONTRACT_VERSION
    assert len(frames) == 3

    # Wrong city_config_hash rejected
    with pytest.raises(InvalidLogError):
        load_replay_log(
            FIXTURES / "replay_sample.jsonl",
            expected_city_config_hash="0" * 64,
        )

    # Out-of-order frames rejected on write and load
    with pytest.raises(InvalidLogError):
        write_replay_log(tmp_path / "ooo.jsonl", header, [frames[2], frames[0]])

    # Duplicate event_id rejected
    with pytest.raises(DuplicateIdError):
        write_replay_log(tmp_path / "dup.jsonl", header, [frames[0], frames[0]])


def test_all_g0_fixtures_and_hand_verifiable_metrics() -> None:
    # Single call fixture
    single = CallRecord.model_validate(read_json(FIXTURES / "single_call.json"))
    assert single.is_test_fixture is True
    assert single.origin_zone_id == "(1,1)"
    assert single.dest_zone_id == "(2,2)"

    # Red-light wait fixture
    red = read_json(FIXTURES / "red_light_wait.json")
    assert red["is_test_fixture"] is True
    assert red["expected_stopped_offset_m"] == 92.0

    # Empty supply fixture
    empty = read_json(FIXTURES / "empty_supply.json")
    assert empty["is_test_fixture"] is True
    snap = FleetSnapshot.model_validate(empty["snapshot"])
    assert len(snap.vehicles) == 3
    assert empty["expected_assignments"] == 0

    # Zero budget fixture
    zb = read_json(FIXTURES / "zero_budget.json")
    assert zb["is_test_fixture"] is True
    zb_snap = FleetSnapshot.model_validate(zb["snapshot"])
    assert zb_snap.remaining_budget == 0.0

    # Hand-verifiable metric examples (V07)
    metric_fx = read_json(FIXTURES / "metric_examples.json")
    assert metric_fx["is_test_fixture"] is True
    for case in metric_fx["cases"]:
        res = compute_forecast_metrics(case["y_true"], case["y_pred"])
        exp = case["expected"]
        assert res.mae == pytest.approx(exp["mae"])
        assert res.rmse == pytest.approx(exp["rmse"])
        if exp["wape"] is None:
            assert res.wape is None
        else:
            assert res.wape == pytest.approx(exp["wape"])
        if exp["mape"] is None:
            assert res.mape is None
        else:
            assert res.mape == pytest.approx(exp["mape"])
        assert res.n_total == exp["n_total"]
        assert res.n_mape_valid == exp["n_mape_valid"]
        assert res.mape_valid_ratio == pytest.approx(exp["mape_valid_ratio"])
        assert res.zero_actual_count == exp["zero_actual_count"]
        assert res.zero_actual_ratio == pytest.approx(exp["zero_actual_ratio"])
