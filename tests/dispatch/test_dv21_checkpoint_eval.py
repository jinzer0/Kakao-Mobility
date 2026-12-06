"""Unit and local fixture checks; no real-data scoring or CUDA job."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from itertools import islice, product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from common.errors import RunStatus, SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH, HISTORY_WINDOW_STEPS, NUM_FEATURES
from common.spatial import ZONE_IDS, load_city_config
from common.storage import read_json, sha256_file, write_json, write_parquet
from module1_simulation.engine.world import TrafficWorld
from module4_dispatch.policies import DispatchConfig, DriverResponseSettings
from module4_dispatch.rl_value import ZoneValueNetwork
from module4_dispatch.runner import ScenarioForecastProvider, default_scenario_spec
from scripts.dv21_checkpoint_eval import (
    ARMS,
    CUTOFF,
    DEV,
    FINAL,
    GRU_STATE,
    GRU_WEIGHTS,
    METRIC_RULE,
    ORIGINAL_META,
    ORIGINAL_WEIGHTS,
    POLICY,
    SOURCE_METADATA_SHA256,
    CheckpointPin,
    InputPins,
    Models,
    Phase,
    code_sha256,
    evaluate_cell,
    load_view,
    main,
    read_frozen_protocol,
    training_evidence,
    window_row,
    write_paired_csv,
)
from scripts.dv21_policy_experiments import SCENARIOS, Cell, SweepRunRow, Window, bin_time
from scripts.pipeline_contract import RunManifest, write_run_manifest


@pytest.mark.parametrize(
    ("phase", "lo", "hi", "seeds"),
    [
        (DEV, 141120, 147168, range(201, 211)),
        (FINAL, 147168, 153216, range(101, 111)),
    ],
)
def test_plans_keep_their_own_half_open_window_and_seed_sets(
    phase: Phase, lo: int, hi: int, seeds: range
) -> None:
    windows = phase.windows()
    assert len(windows) == 60
    assert {(window.scenario, window.seed) for window in windows} == set(product(SCENARIOS, seeds))
    assert all(bin_time(lo) <= w.start < w.end <= bin_time(hi) for w in windows)
    assert all(
        len({w.week for w in windows if w.scenario == scenario}) == 3 for scenario in SCENARIOS
    )


class FixedZoneValues(ZoneValueNetwork):
    def __init__(self, peak: float) -> None:
        super().__init__(hidden_dim=2)
        self.values = tuple(peak if zone == "(1,1)" else 0.0 for zone in ZONE_IDS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.values, dtype=x.dtype, device=x.device)


def test_paired_csv_reports_distinct_value_effects_and_larger_fleet_kpis(tmp_path: Path) -> None:
    models = Models(
        load_city_config(),
        {"original": FixedZoneValues(0), "18w": FixedZoneValues(20)},
        DispatchConfig(driver_response=DriverResponseSettings(base_logit=50)),
        "cpu",
    )
    window = Window("normal", 201, bin_time(141120))
    forecast = ScenarioForecastProvider(default_scenario_spec("normal"))
    runs: list[SweepRunRow] = []

    def history(_at: datetime, _world: TrafficWorld) -> np.ndarray:
        return np.zeros((1, HISTORY_WINDOW_STEPS, NUM_FEATURES), dtype=np.float32)

    pairs = []
    for fleet in (3, 5):
        rows, cell_pairs = evaluate_cell(Cell(window, fleet, (), history), models, forecast)
        runs.extend(SweepRunRow(**window_row(window), **row, fleet=fleet) for row in rows)
        pairs.extend(cell_pairs)
    path = tmp_path / "paired.csv"
    write_paired_csv(path, pairs, runs)
    with path.open(newline="", encoding="utf-8") as file:
        first, second = csv.DictReader(file)
    assert first["original.incentives.paid"] == "0.0"
    assert float(first["delta.incentives.paid"]) == float(first["candidate.incentives.paid"]) > 0
    assert first["delta.boarded_wait.p99_s"] == ""
    assert first["calls_sha256"] == second["calls_sha256"]
    vehicle_columns = {key for key in second if key.startswith("delta.driver_take_home.vehicle:")}
    assert sum(bool(first[key]) for key in vehicle_columns) == 3
    assert sum(bool(second[key]) for key in vehicle_columns) == 5


@pytest.mark.parametrize("overlap", [False, True])
def test_training_receipt_accepts_exact_cutoff_but_rejects_overlap(
    tmp_path: Path, overlap: bool
) -> None:
    train_start = CUTOFF - timedelta(weeks=18)
    start, end = train_start.isoformat(), CUTOFF.isoformat()
    far_end = CUTOFF + timedelta(seconds=int(overlap))
    bounds = {"train_start": start, "train_end": end}
    # Include all seeds without copying trainer implementation or requiring a trained model.
    ordered = sorted(product(range(1, 97), SCENARIOS, (3, 5, 10)), key=lambda row: row[1:])
    schedule = islice(ordered, 960)
    device = "cuda:0"
    episodes = [
        dict(
            seed=seed,
            scenario=scenario,
            fleet_size=fleet,
            call_count=1,
            start=(far_end - timedelta(minutes=30)).isoformat(),
            end=far_end.isoformat(),
            forecast_device=device,
            value_device=device,
        )
        for seed, scenario, fleet in schedule
    ]
    window_file = write_json(
        tmp_path / "train_windows.json", bounds | {"episode_count": 960, "episodes": episodes}
    )
    weights = tmp_path / "value_net.pt"
    weights.write_bytes(b"fixture")
    meta = write_json(
        tmp_path / "value_meta.json",
        bounds
        | {
            "dataset_manifest": {
                "dataset_start": start,
                "dataset_end": end,
                "view_name": "train_18w",
                "source_metadata_sha256": SOURCE_METADATA_SHA256,
            },
            "initialization": {
                "mode": "warm_start_weights_only",
                "model_version": "rl_value_smdp_v2",
                "value_net_sha256": ORIGINAL_WEIGHTS,
                "value_meta_sha256": ORIGINAL_META,
            },
            "hyperparams": {
                "duration_s": 1800,
                "fleet_sizes": [3, 5, 10],
                "scenarios": list(SCENARIOS),
                "nyc_demand_scale": 0.08,
            },
            "episodes_collected": 960,
            "train_windows_sha256": sha256_file(window_file),
            "device_used": device,
            "total_collected_transitions": 9,
            "train_seeds": list(range(1, 97)),
            "forecast_checkpoint_sha256": GRU_WEIGHTS,
            "forecast_preprocessing_sha256": GRU_STATE,
            "dispatch_config_sha256": "config",
        },
    )
    manifest = write_run_manifest(
        tmp_path,
        RunManifest(
            run_id="testing_training",
            stage="g4_rl_value_train",
            status=RunStatus.SUCCEEDED,
            city_config_hash="city",
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            git_sha="fixture",
            master_seed=1,
            policy_name=POLICY,
            environment={"device_used": device},
            artifact_hashes={
                "value_net": sha256_file(weights),
                "value_meta": sha256_file(meta),
                "train_windows": sha256_file(window_file),
            },
        ),
    )
    pins = InputPins(
        forecast=CheckpointPin(root=tmp_path, sha256={}),
        checkpoints={
            "18w": CheckpointPin(
                root=tmp_path,
                sha256={x.name: sha256_file(x) for x in (weights, meta, window_file, manifest)},
            )
        },
        code_sha256="fixture",
        dispatch_sha256="config",
    )
    if overlap:
        with pytest.raises(SchemaValidationError, match="out-of-training-bounds"):
            training_evidence("18w", pins)
    else:
        evidence = training_evidence("18w", pins)
        assert (evidence["episode_count"], evidence["distinct_window_count"]) == (960, 1)
        assert evidence["visited_end"] == end


def test_freeze_pins_dev_selection_and_does_not_need_final_data(tmp_path: Path) -> None:
    final = tmp_path / "final"  # Deliberately absent during freeze.
    inputs = InputPins(
        forecast=CheckpointPin(root=tmp_path / "gru", sha256={}),
        checkpoints={arm: CheckpointPin(root=tmp_path / arm, sha256={}) for arm in ARMS},
        code_sha256=code_sha256(),
        dispatch_sha256="fixture",
    )
    artifact_names = (
        "windows.json",
        "call_streams.json",
        "runs.json",
        "pairs.json",
        "paired_metrics.csv",
        "summary.json",
    )
    hashes = {name: sha256_file(write_json(tmp_path / name, [])) for name in artifact_names}
    manifest = write_json(
        tmp_path / "manifest.json",
        {
            "arms": ARMS,
            "split": "dev",
            "smoke": False,
            "run_count": 720,
            "pair_count": 540,
            "eval_bins": [141120, 147168],
            "metric_rule": METRIC_RULE,
            "data_root": str(tmp_path / "dev"),
            "inputs": inputs.model_dump(mode="json"),
            "artifact_sha256": hashes,
        },
    )
    protocol = tmp_path / "protocol.json"
    assert (
        main(
            [
                "freeze-final",
                "--dev-manifest",
                str(manifest),
                "--selected",
                "26w",
                "--final-data-dir",
                str(final),
                "--final-metadata-sha256",
                "e" * 64,
                "--output",
                str(protocol),
            ]
        )
        == 0
    )
    digest = sha256_file(protocol)
    frozen = read_frozen_protocol(protocol, digest)
    assert (frozen.selected, frozen.final_root, frozen.cutoff) == ("26w", final, CUTOFF.isoformat())
    assert not final.exists()
    options = [
        "--frozen-protocol",
        str(protocol),
        "--protocol-sha256",
        digest,
        "--output-dir",
        str(tmp_path / "scores"),
    ]
    with pytest.raises(SystemExit) as missing_confirmation:
        main(["final", *options])
    assert missing_confirmation.value.code == 2
    write_json(protocol, read_json(protocol) | {"selected": "52w"})
    with pytest.raises(SchemaValidationError, match="protocol SHA-256 differs"):
        main(["final", "--confirm-final", *options])
    assert not (tmp_path / "scores").exists()


def test_final_rejects_substituted_metadata_before_loading_any_table(tmp_path: Path) -> None:
    root = tmp_path / "final"
    write_json(root / "metadata.json", {"view_name": "dev"})
    with pytest.raises(SchemaValidationError, match="final metadata hash differs"):
        load_view(root, FINAL, "city", "a" * 64)


@pytest.mark.parametrize("outside", [False, True])
def test_final_view_keeps_context_but_rejects_calls_at_exclusive_end(
    tmp_path: Path, outside: bool
) -> None:
    phase = Phase("final", FINAL.start, FINAL.start + 6, FINAL.seeds)
    lo, hi = bin_time(phase.start), bin_time(phase.end)
    context = lo - timedelta(days=9)
    root = tmp_path / "final"
    tables = {
        "calls": pd.DataFrame(
            {
                "call_id": ["context", "target"],
                "requested_at": [
                    context.isoformat(),
                    (hi - timedelta(seconds=not outside)).isoformat(),
                ],
            }
        ),
        "bin_observations": pd.DataFrame(
            [
                {"bin_start": bin_time(index).isoformat(), "zone_id": zone, "calls_missing": False}
                for index, zone in product(range(phase.start, phase.end), ZONE_IDS)
            ]
        ),
        **{name: pd.DataFrame() for name in ("weather", "events", "traffic")},
    }
    path = write_json(
        root / "metadata.json",
        {
            "view_name": "final",
            "source": "nyc_tlc_yellow_2025_2026",
            "is_synthetic": False,
            "source_provenance": {"metadata_sha256": SOURCE_METADATA_SHA256},
            "city_config_hash": "city",
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "step_s": 300,
            "num_bins": int((hi - context).total_seconds() // 300),
            "start_time": context.isoformat(),
            "target_start_time": lo.isoformat(),
            "target_end_time": hi.isoformat(),
            "end_time": hi.isoformat(),
            "file_hashes": {
                name: sha256_file(write_parquet(root / f"{name}.parquet", table))
                for name, table in tables.items()
            },
        },
    )
    if outside:
        with pytest.raises(SchemaValidationError, match="calls contains rows outside"):
            load_view(root, phase, "city", sha256_file(path))
    else:
        data = load_view(root, phase, "city", sha256_file(path))
        assert data.tables["calls"]["call_id"].tolist() == ["context", "target"]


def test_dev_cli_refuses_to_score_without_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = [
        "dev",
        "--checkpoint-dir",
        str(tmp_path / "gru"),
        "--nyc-data-dir",
        str(tmp_path / "dev"),
    ]
    for arm in ARMS:
        args.extend([f"--d-{arm}-dir", str(tmp_path / arm)])
    output = tmp_path / "smoke"
    with pytest.raises(SchemaValidationError, match="CUDA is required"):
        main([*args, "--smoke", "--output-dir", str(output)])
    assert not output.exists()
