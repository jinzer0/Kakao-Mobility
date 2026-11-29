"""G1 & G3 end-to-end integration tests connecting W1 (data/prediction) and W2 (engine/dispatch)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from common.errors import SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.protocols import CallRecord, ForecastBatch
from common.replay import load_replay_log
from common.spatial import compute_city_config_hash, load_city_config
from common.storage import read_json, sha256_file, write_json
from data.generate import generate_dataset, load_synthetic_config, save_dataset_bundle
from module2_preprocessing.pipeline import run_preprocessing_pipeline
from module3_prediction.dataset import load_preprocessed_splits
from module3_prediction.models import build_model
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.policies import load_dispatch_config
from module4_dispatch.runner import (
    ScenarioForecastProvider,
    default_scenario_spec,
    override_scenario_duration,
    run_closed_loop,
)
from scripts.run_experiments import (
    RealModelGuardProvider,
    make_closed_loop_history_builder,
    run_experiment_suite,
)


def _create_tiny_real_checkpoint(tmp_path: Path) -> Path:
    """Run W1 small synthetic generation + preprocessing + save real GRU checkpoint."""
    data_dir = tmp_path / "small_data"
    prep_dir = tmp_path / "small_prep"
    ckpt_dir = tmp_path / "tiny_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    city_cfg = load_city_config("configs/city.yaml")
    synth_cfg = load_synthetic_config("configs/synthetic_data.yaml")
    bundle = generate_dataset(synth_cfg, city=city_cfg, mode="smoke")
    save_dataset_bundle(bundle, data_dir, run_id="integ_small_data")
    run_preprocessing_pipeline(
        data_dir=data_dir,
        features_config_path="configs/features.yaml",
        output_dir=prep_dir,
        run_id="integ_small_prep",
    )
    res = load_preprocessed_splits(prep_dir)

    torch.manual_seed(42)
    model = build_model(
        "gru",
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        output_activation="softplus",
        effective_history_steps=24,
    )
    # Run 2 optimization steps on real preprocessed train batch
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    xb = torch.from_numpy(res.X_train[:8])
    yb = torch.from_numpy(res.y_train[:8])
    for _ in range(2):
        optimizer.zero_grad()
        loss = torch.nn.functional.smooth_l1_loss(model(xb), yb)
        loss.backward()
        optimizer.step()

    ckpt_payload = {
        "model_version": "gru_h16_l1_seed42_integ",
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
        "best_epoch": 2,
        "best_val_loss": float(loss.item()),
        "reproducibility": {"seed": 42, "device_used": "cpu"},
        "model_state_dict": model.state_dict(),
    }
    torch.save(ckpt_payload, ckpt_dir / "checkpoint.pt")
    write_json(ckpt_dir / "preprocessing_state.json", res.state.to_dict())
    return ckpt_dir


def test_g1_single_call_end_to_end_w1_to_w2(tmp_path: Path) -> None:
    """G1: Single W1 synthetic call -> W2 dispatch/pickup/dropoff -> replay JSONL integrity."""
    city_cfg = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city_cfg)
    disp_cfg = load_dispatch_config("configs/dispatch.yaml")

    synth_cfg = load_synthetic_config("configs/synthetic_data.yaml")
    gen = generate_dataset(synth_cfg, city=city_cfg, mode="smoke")
    assert len(gen.calls_df) >= 1
    row = gen.calls_df.iloc[0]
    first_call = CallRecord(
        call_id=str(row["call_id"]),
        requested_at="2026-05-01T18:00:10+09:00",
        origin_x_m=float(row["origin_x_m"]),
        origin_z_m=float(row["origin_z_m"]),
        origin_lat=float(row["origin_lat"]),
        origin_lon=float(row["origin_lon"]),
        origin_zone_id=str(row["origin_zone_id"]),
        origin_geohash=str(row["origin_geohash"]),
        dest_x_m=float(row["dest_x_m"]),
        dest_z_m=float(row["dest_z_m"]),
        dest_lat=float(row["dest_lat"]),
        dest_lon=float(row["dest_lon"]),
        dest_zone_id=str(row["dest_zone_id"]),
        dest_geohash=str(row["dest_geohash"]),
        max_wait_s=600,
        is_synthetic=True,
        is_test_fixture=False,
        seed=int(row["seed"]),
    )

    spec = override_scenario_duration(default_scenario_spec("normal"), 600)
    replay_path = tmp_path / "g1_replay.jsonl"
    run_id = "g1_single_call_run"

    result = run_closed_loop(
        city_config=city_cfg,
        scenario=spec,
        policy_name="A_baseline",
        master_seed=101,
        run_id=run_id,
        dispatch_config=disp_cfg,
        calls=[first_call],
        replay_output_path=replay_path,
    )

    assert result.kpis.total_calls == 1
    assert result.kpis.completed_count == 1
    assert result.kpis.abandoned_count == 0
    assert result.replay_path == replay_path
    assert result.replay_sha256 == sha256_file(replay_path)

    # Validate replay integrity & matching run_id / city_config_hash
    header, frames = load_replay_log(replay_path, expected_city_config_hash=city_hash)
    assert len(frames) > 2
    assert header.run_id == run_id
    assert header.city_config_hash == city_hash
    assert header.is_test_fixture is False


def test_g3_closed_loop_real_checkpoint_no_fixture(tmp_path: Path) -> None:
    """G3: Real W1 CheckpointForecastProvider -> W2 closed-loop A/B/C & replay export."""
    city_cfg = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city_cfg)
    ckpt_dir = _create_tiny_real_checkpoint(tmp_path)

    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(ckpt_dir, device="cpu")
    guarded = RealModelGuardProvider(raw_provider)

    spec = override_scenario_duration(default_scenario_spec("concentrated_demand"), 600)
    hist_builder = make_closed_loop_history_builder(spec, guarded.state)
    disp_cfg = load_dispatch_config("configs/dispatch.yaml")

    for policy_name in ("A_baseline", "B_reposition_zero_bonus", "C_dynamic_incentive"):
        replay_path = tmp_path / f"g3_{policy_name}.jsonl"
        rid = f"g3_closed_{policy_name}_s101"
        res = run_closed_loop(
            city_config=city_cfg,
            scenario=spec,
            policy_name=policy_name,  # type: ignore[arg-type]
            master_seed=101,
            run_id=rid,
            dispatch_config=disp_cfg,
            forecast_provider=guarded,
            replay_output_path=replay_path,
            history_builder=hist_builder,
        )
        assert res.replay_path == replay_path
        assert res.replay_sha256 == sha256_file(replay_path)
        header, frames = load_replay_log(replay_path, expected_city_config_hash=city_hash)
        assert header.run_id == rid
        assert header.city_config_hash == city_hash
        assert len(frames) > 0

    assert guarded.call_count >= 9  # 3 policies x >=3 forecast calls

    # Also test run_experiment_suite end-to-end on 1 scenario x 2 seeds
    exp_out = tmp_path / "exp_out"
    summary = run_experiment_suite(
        checkpoint_dir=ckpt_dir,
        output_dir=exp_out,
        run_id="g3_suite_smoke",
        device="cpu",
        scenarios=["normal"],
        seeds=[101, 102],
        duration_s=300,
        run_driver_sensitivity=False,
        run_supply_sensitivity=False,
        replay_scenarios=["normal"],
        replay_seed=101,
    )
    assert summary["is_test_fixture"] is False
    assert summary["city_config_hash"] == city_hash
    assert summary["forecast_provider_calls"] > 0
    assert (exp_out / "_SUCCEEDED").exists()
    manifest = read_json(exp_out / "run_manifest.json")
    assert manifest["status"] == "succeeded"
    assert manifest["city_config_hash"] == city_hash


def test_real_model_guard_rejects_fixture_provider() -> None:
    """Verify RealModelGuardProvider fails closed if a fixture forecast is returned."""

    class _FakeFixtureInner:
        state: Any = None
        model_version = "fixture"
        data_version = "fixture"

        def predict(
            self,
            as_of: datetime,
            history: np.ndarray[Any, np.dtype[np.float32]],
            known_external: Any | None = None,
        ) -> ForecastBatch:
            return ScenarioForecastProvider(default_scenario_spec("normal")).predict(
                as_of, history, known_external
            )

    guard = RealModelGuardProvider(_FakeFixtureInner())  # type: ignore[arg-type]
    dummy_hist = np.zeros((1, 24, 120), dtype=np.float32)
    with pytest.raises(SchemaValidationError, match="Fixture forecast detected"):
        guard.predict(datetime.fromisoformat("2026-05-01T18:00:00+09:00"), dummy_hist)


def test_real_nyc_closed_loop_experiment_suite_smoke(tmp_path: Path) -> None:
    """Verify run_experiment_suite with --nyc-data-dir and extended KPIs end-to-end."""
    import json

    from data.nyc_tlc import (
        NYC_TZ,
        build_nyc_dataset_from_frames,
        load_nyc_config,
        parse_open_meteo_hourly,
        save_nyc_dataset_bundle,
    )

    ckpt_dir = _create_tiny_real_checkpoint(tmp_path)
    cfg = load_nyc_config("configs/nyc_real_data.yaml")
    city = load_city_config("configs/city.yaml")
    lookup_df = pd.DataFrame(
        [
            (68, "Manhattan", "East Chelsea", "Yellow Zone"),
            (90, "Manhattan", "Flatiron", "Yellow Zone"),
            (107, "Manhattan", "Gramercy", "Yellow Zone"),
            (48, "Manhattan", "Clinton East", "Yellow Zone"),
            (161, "Manhattan", "Midtown Center", "Yellow Zone"),
            (170, "Manhattan", "Murray Hill", "Yellow Zone"),
            (142, "Manhattan", "Lincoln Square East", "Yellow Zone"),
            (163, "Manhattan", "Midtown North", "Yellow Zone"),
            (237, "Manhattan", "Upper East Side South", "Yellow Zone"),
        ],
        columns=["LocationID", "Borough", "Zone", "service_zone"],
    )
    start_local = datetime(2025, 1, 6, 0, 0, tzinfo=NYC_TZ)
    utc_start = start_local.astimezone(timezone.utc)
    times = [(utc_start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(50)]
    w_json = tmp_path / "om.json"
    w_json.write_text(
        json.dumps(
            {
                "hourly": {
                    "time": times,
                    "temperature_2m": [5.0] * len(times),
                    "precipitation": [0.0] * len(times),
                }
            }
        ),
        encoding="utf-8",
    )
    weather_df = parse_open_meteo_hourly(w_json)
    pu_ids = [68, 90, 107, 48, 161, 170, 142, 163, 237]
    records: list[dict[str, object]] = []
    for h in range(48):
        for k in range(10):
            pu = pu_ids[(h + k) % len(pu_ids)]
            do = pu_ids[(h + k + 1) % len(pu_ids)]
            pu_dt = start_local + timedelta(hours=h, minutes=(k * 3) % 30)
            do_dt = pu_dt + timedelta(minutes=8)
            records.append(
                {
                    "pickup_epoch": int(pu_dt.timestamp()),
                    "dropoff_epoch": int(do_dt.timestamp()),
                    "pu_id": pu,
                    "do_id": do,
                    "trip_distance_mi": 1.5,
                }
            )
    trips_df = pd.DataFrame(records).sort_values(["pickup_epoch", "pu_id"]).reset_index(drop=True)
    bundle = build_nyc_dataset_from_frames(
        trips_df, lookup_df, weather_df, cfg, city=city, mode="smoke", hours=48
    )
    nyc_dir = tmp_path / "nyc_data"
    save_nyc_dataset_bundle(bundle, nyc_dir, run_id="nyc_integ_smoke")

    exp_out = tmp_path / "nyc_exp"
    summary = run_experiment_suite(
        checkpoint_dir=ckpt_dir,
        output_dir=exp_out,
        run_id="nyc_suite_smoke",
        device="cpu",
        scenarios=["normal"],
        seeds=[101],
        duration_s=300,
        run_driver_sensitivity=False,
        run_supply_sensitivity=False,
        replay_scenarios=["normal"],
        replay_seed=101,
        nyc_data_dir=nyc_dir,
        nyc_demand_scale=0.5,
        default_taxis=5,
    )
    assert summary["data_source"] == "nyc_tlc_yellow_2025"
    assert summary["base_taxis"] == 5
    assert summary["is_test_fixture"] is False
    assert "C_minus_B_roi" in summary["paired_comparisons"]["normal:medium:t5"]
    assert (exp_out / "_SUCCEEDED").exists()
