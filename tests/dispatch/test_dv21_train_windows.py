"""Explicit NYC interval and D v2 warm-start regression tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import torch

from common.errors import SchemaValidationError
from common.features import FEATURE_NAMES, FEATURE_SCHEMA_HASH
from common.spatial import compute_city_config_hash, load_city_config
from common.storage import read_json, sha256_file, write_json, write_parquet
from module2_preprocessing.pipeline import PreprocessingState
from module3_prediction.models import build_model
from module4_dispatch.rl_value import ZoneValueNetwork, load_value_checkpoint, save_value_checkpoint
from module4_dispatch.runner import ScenarioName, default_scenario_spec, generate_scenario_calls
from scripts.train_rl_value import (
    _NYCTrainWindowContext,
    _TrainInterval,
    main,
    train_rl_value_network,
)

START = "2025-11-02T06:25:00+00:00"
END = "2025-11-02T06:30:00+00:00"
CITY_CONFIG = Path("configs/city.yaml")
SOURCE = "nyc_tlc_yellow_2025_2026_fixture"


@pytest.fixture
def nyc_view(tmp_path: Path) -> Path:
    view = tmp_path / "train_fixture"
    city = load_city_config(CITY_CONFIG)
    call = generate_scenario_calls(city, default_scenario_spec("normal"), master_seed=1)[
        0
    ].model_dump()
    times = [
        ("before", "2025-11-02T06:24:59.999999+00:00"),
        ("start", START),
        ("inside", "2025-11-02T06:29:59.999999+00:00"),
        ("end", END),
    ]
    paths = {
        "calls": write_parquet(
            view / "calls.parquet",
            pd.DataFrame(
                [{**call, "call_id": call_id, "requested_at": time} for call_id, time in times]
            ),
        ),
        "weather": write_parquet(
            view / "weather.parquet",
            pd.DataFrame(
                [
                    {
                        "record_type": "observed",
                        "valid_at": time,
                        "available_at": time,
                        "precip_mm": 5.0,
                        "temp_c": 12.0,
                    }
                    for time in (
                        "2025-11-02T05:50:00+00:00",  # First 01:00 NYC hour, EDT
                        "2025-11-02T06:25:00+00:00",  # Second 01:00 NYC hour, EST
                        END,
                        "2025-11-02T10:05:00+00:00",
                    )
                ]
            ),
        ),
        "events": write_parquet(view / "events.parquet", pd.DataFrame()),
        "traffic": write_parquet(view / "traffic.parquet", pd.DataFrame()),
    }
    write_json(
        view / "metadata.json",
        {
            "source": SOURCE,
            "is_synthetic": False,
            "view_name": view.name,
            "timezone": "America/New_York",
            "step_s": 300,
            "num_bins": 1152,
            "start_time": "2025-11-01T00:00:00Z",
            "end_time": "2025-11-05T00:00:00Z",
            "target_start_time": "2025-11-02T00:00:00Z",
            "target_end_time": "2025-11-04T00:00:00Z",
            "file_hashes": {name: sha256_file(path) for name, path in paths.items()},
        },
    )
    return view


@pytest.fixture
def prep_state() -> PreprocessingState:
    n = len(FEATURE_NAMES)
    return PreprocessingState(
        schema_version="1.0.0",
        scaler_version="scaler_fixture",
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        city_config_hash=compute_city_config_hash(load_city_config(CITY_CONFIG)),
        step_s=300,
        feature_names=tuple(FEATURE_NAMES),
        mean=(0.0,) * n,
        std=(1.0,) * n,
        scaled_mask=(False,) * n,
        train_medians={},
        holidays=(),
        timezone="America/New_York",
    )


@pytest.mark.parametrize("scenario", ["normal", "rain", "unannounced_event", "obstacle"])
def test_exact_fit_uses_both_cutoffs_even_when_scenario_slot_does_not_fit(
    nyc_view: Path, prep_state: PreprocessingState, scenario: ScenarioName
) -> None:
    interval = _TrainInterval.from_metadata(START, END, nyc_view / "metadata.json")
    context = _NYCTrainWindowContext(nyc_view, CITY_CONFIG, interval)

    spec, calls, _ = context.select_window_and_calls(
        scenario, seed=2, duration_s=300, demand_scale=1.0, num_taxis=3, state=prep_state
    )

    assert datetime.fromisoformat(spec.start_time) == datetime.fromisoformat(START)
    assert spec.duration_s == 300
    assert [call.call_id for call in calls] == ["start", "inside"]


@pytest.mark.parametrize(
    ("lo", "hi", "expected"),
    [
        ("2025-11-02T05:45:00Z", "2025-11-02T06:45:00Z", "2025-11-02T06:00:00+00:00"),
        ("2025-11-02T09:45:00Z", "2025-11-02T10:20:00Z", "2025-11-02T09:50:00+00:00"),
    ],
)
def test_rain_selects_eligible_dst_hour_or_latest_complete_fallback(
    nyc_view: Path, prep_state: PreprocessingState, lo: str, hi: str, expected: str
) -> None:
    interval = _TrainInterval.from_metadata(lo, hi, nyc_view / "metadata.json")
    context = _NYCTrainWindowContext(nyc_view, CITY_CONFIG, interval)

    spec, _, _ = context.select_window_and_calls(
        "rain", seed=1, duration_s=1800, demand_scale=1.0, num_taxis=3, state=prep_state
    )

    assert datetime.fromisoformat(spec.start_time) == datetime.fromisoformat(expected)


@pytest.mark.parametrize(
    ("lo", "hi", "duration_s", "reason"),
    [
        (None, END, 300, "both train_start and train_end"),
        ("2025-11-02T06:25:00", END, 300, "timezone required"),
        (END, START, 300, "train_start < train_end"),
        ("2025-10-31T00:00:00Z", END, 300, "outside NYC dataset"),
        (START, "2025-11-04T00:00:01Z", 300, "target bounds"),
        (START, END, 301, "does not fit"),
    ],
)
def test_invalid_interval_fails_before_checkpoint_loading(
    tmp_path: Path, nyc_view: Path, lo: str | None, hi: str, duration_s: int, reason: str
) -> None:
    with pytest.raises(SchemaValidationError, match=reason):
        train_rl_value_network(
            checkpoint_dir=tmp_path / "unused",
            output_dir=tmp_path / "out",
            nyc_data_dir=nyc_view,
            train_start=lo,
            train_end=hi,
            duration_s=duration_s,
        )


def test_labeled_holdout_cannot_be_used_as_training_even_with_matching_bounds(
    tmp_path: Path, nyc_view: Path
) -> None:
    path = nyc_view / "metadata.json"
    write_json(path, {**read_json(path), "view_name": "dev"})

    with pytest.raises(SchemaValidationError, match="Cannot train on NYC view"):
        train_rl_value_network(
            checkpoint_dir=tmp_path / "unused",
            output_dir=tmp_path / "out",
            nyc_data_dir=nyc_view,
            train_start=START,
            train_end=END,
        )


@pytest.mark.parametrize(
    ("device", "workers"),
    [
        ("cpu", "2"),
        pytest.param(
            "mps",
            "1",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
        pytest.param(
            "cuda",
            "1",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_explicit_cli_warm_start_and_worker_windows_are_saved(
    tmp_path: Path, nyc_view: Path, prep_state: PreprocessingState, device: str, workers: str
) -> None:
    v2 = ZoneValueNetwork(hidden_dim=8)
    init_weights, _ = save_value_checkpoint(
        tmp_path / "v2",
        v2,
        city_config_hash=prep_state.city_config_hash,
        train_seeds=[1],
        hyperparams={},
        training_loss_history=[],
    )
    init_sha = sha256_file(init_weights)
    forecast = tmp_path / "forecast"
    model_config = {
        "model_type": "gru",
        "hidden_dim": 8,
        "num_layers": 1,
        "dropout": 0.0,
        "output_activation": "softplus",
        "effective_history_steps": 24,
    }
    gru = build_model("gru", hidden_dim=8, num_layers=1, dropout=0.0, output_activation="softplus")
    write_json(forecast / "preprocessing_state.json", prep_state.to_dict())
    torch.save(
        {
            "model_config": model_config,
            "model_version": "gru_fixture",
            "data_version": "forecast_fixture",
            "model_state_dict": gru.state_dict(),
        },
        forecast / "checkpoint.pt",
    )
    out = tmp_path / "trained"
    expected_device = str(torch.empty(0, device=device).device)

    assert (
        main(
            [
                "--policy",
                "D",
                "--checkpoint-dir",
                str(forecast),
                "--init-checkpoint-dir",
                str(init_weights.parent),
                "--init-checkpoint-sha256",
                init_sha,
                "--nyc-data-dir",
                str(nyc_view),
                "--train-start",
                START,
                "--train-end",
                END,
                "--output-dir",
                str(out),
                "--scenarios",
                "normal",
                "--train-seeds",
                "1",
                "2",
                "--fleet-sizes",
                "3",
                "--iterations",
                "1",
                "--episodes-per-iter",
                "2",
                "--epochs-per-iter",
                "1",
                "--duration-s",
                "300",
                "--nyc-demand-scale",
                "1.0",
                "--lr",
                "0",
                "--workers",
                workers,
                "--device",
                device,
            ]
        )
        == 0
    )

    trained, meta = load_value_checkpoint(out)
    for key, expected in v2.state_dict().items():
        torch.testing.assert_close(trained.state_dict()[key], expected, rtol=0, atol=0)
    windows = out / "train_windows.json"
    episodes = read_json(windows)["episodes"]
    assert sorted((e["scenario"], e["fleet_size"], e["seed"]) for e in episodes) == [
        ("normal", 3, 1),
        ("normal", 3, 2),
    ]
    assert {(e["start"], e["end"], e["call_count"]) for e in episodes} == {(START, END, 2)}
    assert {(e["forecast_device"], e["value_device"]) for e in episodes} == {
        (expected_device, expected_device)
    }
    assert meta["model_version"] == "rl_value_smdp_v2.1"
    assert meta["policy_name"] == "D_rl_value_dispatch"
    assert meta["data_source"] == SOURCE and meta["initialization"]["value_net_sha256"] == init_sha
    assert meta["dataset_manifest"]["sha256"]["calls.parquet"] == sha256_file(
        nyc_view / "calls.parquet"
    )
    assert meta["train_windows_sha256"] == sha256_file(windows)
    manifest = read_json(out / "run_manifest.json")
    assert manifest["artifact_hashes"]["train_windows"] == sha256_file(windows)
    assert manifest["environment"]["device_used"] == expected_device
