"""Compare DV21 training windows without changing the D v2 strategy."""
# Kept in one script to leave the existing dev-only sweep and contracts unchanged.

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Final, Literal, TypedDict

import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict

from common.errors import RunStatus, SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.ids_time import parse_kst_timestamp
from common.protocols import ForecastProvider
from common.spatial import ZONE_IDS, CityConfig, compute_city_config_hash, load_city_config
from common.storage import read_json, read_parquet, sha256_canonical_json, sha256_file, write_json
from module3_prediction.models import GRUForecaster
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.policies import DispatchConfig, load_dispatch_config
from module4_dispatch.rl_value import RLValueConfig, ZoneValueNetwork, load_value_checkpoint
from scripts.dv21_data_views import SOURCE_METADATA_SHA256
from scripts.dv21_policy_experiments import (
    DEV_END,
    DEV_START,
    DURATION_S,
    FLEETS,
    NYC_TZ,
    SCENARIOS,
    SEEDS,
    STEP_S,
    TABLES,
    Cell,
    DevInterval,
    FixedModels,
    PairRow,
    RealData,
    RunRow,
    Scalar,
    SweepRunRow,
    Window,
    WindowRow,
    bin_time,
    run_cell,
    select_windows,
    summarize,
)
from scripts.pipeline_contract import RunManifest
from scripts.run_experiments import RealModelGuardProvider, _CachedForecastProvider, _git_sha

Candidate = Literal["18w", "26w", "52w"]
PhaseName = Literal["dev", "final"]
WEEKS: Final[tuple[Candidate, ...]] = ("18w", "26w", "52w")
ARMS: Final = ("original", *WEEKS)
FINAL_SEEDS: Final = tuple(range(101, 111))
TRAIN_SEEDS: Final = tuple(range(1, 97))
CUTOFF: Final = bin_time(DEV_START)
DEMAND_SCALE: Final = 0.08
EPISODES: Final = 960
POLICY: Final = "D_rl_value_dispatch"
METRIC_RULE: Final = "candidate-minus-original; undefined stays null; week-block summaries"
GRU_WEIGHTS: Final = "beeac25329ea44b6046911bab1fb245870d19d7547e9bde3e0d00629dac08536"
GRU_STATE: Final = "dbc00f0fd62e9d98526f5aa0de2ecbeece3f126df8a363f59f00201b6e3d6531"
ORIGINAL_WEIGHTS: Final = "b806d66dd128a1ed87dd7dbd1dc0c5fd5ea6178abc0e46302a8f7e3add98aa6a"
ORIGINAL_META: Final = "0d0ee9ced320852515ccfaf8e570878613e01534d3206b7c528956ecad2bbe86"
DISPATCH_HASH: Final = "6d2f164088d7d655b531449e7b16851066773b807704391b924dd9d79dd3c406"
DISPATCH_PATH: Final = Path("configs/dispatch.yaml")
CITY_PATH: Final = Path("configs/city.yaml")


@dataclass(frozen=True, slots=True)
class Phase:
    name: PhaseName
    start: int
    end: int
    seeds: tuple[int, ...]

    def windows(self) -> list[Window]:
        if self.name == "dev":
            return select_windows(DevInterval(self.start, self.end))
        lo, hi = bin_time(self.start), bin_time(self.end)
        # Same local-time anchor/distribution rule as the dev-only selector.
        first = lo.astimezone(NYC_TZ).replace(hour=0, minute=0, second=0)
        days = (hi.astimezone(NYC_TZ).date() - first.date()).days + 1
        windows: list[Window] = []
        for scenario, (hour, minute, weekdays) in SCENARIOS.items():
            anchors = [
                day.replace(hour=hour, minute=minute).astimezone(lo.tzinfo)
                for offset in range(days)
                if (day := first + timedelta(days=offset)).weekday() in weekdays
            ]
            eligible = [at for at in anchors if lo <= at <= hi - timedelta(seconds=DURATION_S)]
            if not eligible:
                raise SchemaValidationError(f"No full final window for {scenario}")
            windows.extend(
                Window(scenario, seed, eligible[i * len(eligible) // len(self.seeds)])
                for i, seed in enumerate(self.seeds)
            )
        return windows


DEV: Final = Phase("dev", DEV_START, DEV_END, SEEDS)
FINAL: Final = Phase("final", DEV_END, 153216, FINAL_SEEDS)


def window_row(window: Window) -> WindowRow:
    return WindowRow(
        scenario=window.scenario,
        seed=window.seed,
        start_utc=window.start.isoformat(),
        end_utc=window.end.isoformat(),
        week=window.week,
    )


class CheckpointPin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: Path
    sha256: dict[str, str]


class InputPins(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast: CheckpointPin
    checkpoints: dict[str, CheckpointPin]
    code_sha256: str
    dispatch_sha256: str


class FrozenProtocol(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    cutoff: str
    dev_root: Path
    dev_manifest: Path
    dev_manifest_sha256: str
    final_root: Path
    final_metadata_sha256: str
    selected: Candidate
    inputs: InputPins
    final_windows_sha256: str
    fleets: tuple[int, ...]
    demand_scale: float
    metric_rule: str


class DevReceipt(BaseModel):
    split: Literal["dev"]
    smoke: Literal[False]
    arms: tuple[str, ...]
    run_count: int
    pair_count: int
    eval_bins: tuple[int, int]
    metric_rule: str
    data_root: Path
    inputs: InputPins
    artifact_sha256: dict[str, str]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SchemaValidationError(message)


def code_sha256() -> str:
    paths = [
        CITY_PATH,
        Path("docs/research/DV21_EXPERIMENT_PROTOCOL.md"),
        Path("scripts/dv21_checkpoint_eval.py"),
        Path("scripts/dv21_data_views.py"),
        Path("scripts/dv21_policy_experiments.py"),
        Path("scripts/run_experiments.py"),
    ]
    for directory in (
        "common",
        "module1_simulation",
        "module2_preprocessing",
        "module3_prediction",
        "module4_dispatch",
    ):
        # Only the Python runtime tree; never traverse Unity-generated directories.
        paths.extend(Path(directory).glob("*.py"))
    paths.extend(Path("module1_simulation/engine").glob("*.py"))
    return sha256_canonical_json({str(path): sha256_file(path) for path in paths})


def pin(root: Path, names: Sequence[str]) -> CheckpointPin:
    resolved = root.resolve()
    return CheckpointPin(
        root=resolved, sha256={name: sha256_file(resolved / name) for name in names}
    )


def input_pins(forecast_root: Path, checkpoint_roots: Mapping[str, Path]) -> InputPins:
    names = ("value_net.pt", "value_meta.json")
    pins = InputPins(
        forecast=pin(forecast_root, ("checkpoint.pt", "preprocessing_state.json")),
        checkpoints={
            arm: pin(
                checkpoint_roots[arm],
                names
                if arm == "original"
                else (
                    *names,
                    "train_windows.json",
                    "run_manifest.json",
                ),
            )
            for arm in ARMS
        },
        code_sha256=code_sha256(),
        dispatch_sha256=sha256_file(DISPATCH_PATH),
    )
    require(
        pins.forecast.sha256
        == {"checkpoint.pt": GRU_WEIGHTS, "preprocessing_state.json": GRU_STATE}
        and pins.checkpoints["original"].sha256
        == {"value_net.pt": ORIGINAL_WEIGHTS, "value_meta.json": ORIGINAL_META}
        and pins.dispatch_sha256 == DISPATCH_HASH,
        "Expected the original D v2, fixed GRU/scaler, and original dispatch config bytes",
    )
    require(
        len({p.root for p in pins.checkpoints.values()}) == len(ARMS),
        "Each checkpoint must have a distinct root",
    )
    return pins


class TrainingEvidence(TypedDict):
    train_start: str
    train_end: str
    episode_count: int
    distinct_window_count: int
    distinct_utc_date_count: int
    visited_start: str
    visited_end: str
    schedule_sha256: str
    hyperparams_sha256: str
    collected_transitions: int


def training_evidence(arm: str, pins: InputPins) -> TrainingEvidence:
    checkpoint = pins.checkpoints[arm]
    receipt = read_json(checkpoint.root / "train_windows.json")
    meta = read_json(checkpoint.root / "value_meta.json")
    manifest = RunManifest.model_validate(read_json(checkpoint.root / "run_manifest.json"))
    start = CUTOFF - timedelta(weeks=int(arm.removesuffix("w")))
    declared = (start.isoformat(), CUTOFF.isoformat())
    provenance = meta["dataset_manifest"]
    init = meta["initialization"]
    hyperparams = meta["hyperparams"]
    episodes = receipt["episodes"]
    device = meta["device_used"]
    transitions = meta["total_collected_transitions"]
    require(
        (checkpoint.root / "_SUCCEEDED").is_file()
        and manifest.status == RunStatus.SUCCEEDED
        and manifest.policy_name == POLICY
        and manifest.artifact_hashes
        == {
            "value_net": checkpoint.sha256["value_net.pt"],
            "value_meta": checkpoint.sha256["value_meta.json"],
            "train_windows": checkpoint.sha256["train_windows.json"],
        }
        and meta["train_windows_sha256"] == checkpoint.sha256["train_windows.json"]
        and len(episodes) == receipt["episode_count"] == meta["episodes_collected"] == EPISODES
        and (receipt["train_start"], receipt["train_end"]) == declared
        and (meta["train_start"], meta["train_end"]) == declared
        and (provenance["dataset_start"], provenance["dataset_end"]) == declared
        and provenance["view_name"] == f"train_{arm}"
        and provenance["source_metadata_sha256"] == SOURCE_METADATA_SHA256
        and meta["train_seeds"] == list(TRAIN_SEEDS)
        and hyperparams["duration_s"] == DURATION_S
        and hyperparams["fleet_sizes"] == list(FLEETS)
        and hyperparams["scenarios"] == list(SCENARIOS)
        and hyperparams["nyc_demand_scale"] == DEMAND_SCALE
        and meta["forecast_checkpoint_sha256"] == GRU_WEIGHTS
        and meta["forecast_preprocessing_sha256"] == GRU_STATE
        and meta["dispatch_config_sha256"] == pins.dispatch_sha256
        and init["mode"] == "warm_start_weights_only"
        and init["model_version"] == "rl_value_smdp_v2"
        and init["value_net_sha256"] == ORIGINAL_WEIGHTS
        and init["value_meta_sha256"] == ORIGINAL_META
        and device.startswith("cuda:")
        and manifest.environment["device_used"] == device
        and transitions > 0,
        f"Invalid or incomplete frozen training provenance for {arm}",
    )
    schedule = []
    visited = set()
    for episode in episodes:
        lo, hi = (
            parse_kst_timestamp(episode[key]).astimezone(CUTOFF.tzinfo) for key in ("start", "end")
        )
        scenario, seed, fleet = (episode[key] for key in ("scenario", "seed", "fleet_size"))
        require(
            start <= lo < hi <= CUTOFF
            and hi - lo == timedelta(seconds=DURATION_S)
            and scenario in SCENARIOS
            and seed in TRAIN_SEEDS
            and fleet in FLEETS
            and episode["forecast_device"] == episode["value_device"] == device,
            f"Invalid or out-of-training-bounds rollout in {arm}: {episode}",
        )
        schedule.append((scenario, seed, fleet))
        visited.add((lo, hi))
    require(
        len(set(schedule)) == EPISODES and {r[1] for r in schedule} == set(TRAIN_SEEDS),
        f"Invalid training schedule for {arm}",
    )
    return TrainingEvidence(
        train_start=declared[0],
        train_end=declared[1],
        episode_count=len(episodes),
        distinct_window_count=len(visited),
        distinct_utc_date_count=len({lo.date() for lo, _ in visited}),
        visited_start=min(lo for lo, _ in visited).isoformat(),
        visited_end=max(hi for _, hi in visited).isoformat(),
        schedule_sha256=sha256_canonical_json(schedule),
        hyperparams_sha256=sha256_canonical_json(hyperparams),
        collected_transitions=transitions,
    )


def load_view(root: Path, phase: Phase, city_hash: str, metadata_hash: str | None) -> RealData:
    require(root.name == phase.name, f"Expected the materialized {phase.name} view root")
    require(
        phase.name != "final" or metadata_hash is not None,
        "The final view needs a frozen metadata hash",
    )
    path = root / "metadata.json"
    digest = sha256_file(path)
    require(metadata_hash is None or metadata_hash == digest, "Frozen final metadata hash differs")
    meta = read_json(path)
    start, end = bin_time(phase.start), bin_time(phase.end)
    history_start = start - timedelta(days=9)
    require(
        meta["view_name"] == phase.name
        and meta["source_provenance"]["metadata_sha256"] == SOURCE_METADATA_SHA256
        and meta["source"] == "nyc_tlc_yellow_2025_2026"
        and meta["is_synthetic"] is False
        and meta["step_s"] == STEP_S
        and meta["city_config_hash"] == city_hash
        and meta["feature_schema_hash"] == FEATURE_SCHEMA_HASH
        and meta["num_bins"] == (end - history_start) // timedelta(seconds=STEP_S)
        and tuple(
            parse_kst_timestamp(meta[f"{k}_time"])
            for k in ("start", "target_start", "target_end", "end")
        )
        == (history_start, start, end, end),
        f"Expected the canonical hashed {phase.name} NYC view, not another split",
    )
    if phase.name == "dev":
        return RealData.load(root, DevInterval(phase.start, phase.end), city_hash)
    hashes = {table: sha256_file(root / f"{table}.parquet") for table in TABLES}
    require(hashes == meta["file_hashes"], "Final table hashes differ from frozen metadata")
    tables = {table: read_parquet(root / f"{table}.parquet") for table in TABLES}
    for table, column in (("calls", "requested_at"), ("bin_observations", "bin_start")):
        frame = tables[table]
        times = pd.to_datetime(frame[column], utc=True)
        require(
            bool(((times >= history_start) & (times < end)).all()),
            f"{table} contains rows outside the final view",
        )
    obs = tables["bin_observations"].assign(
        bin_start=pd.to_datetime(tables["bin_observations"]["bin_start"], utc=True)
    )
    target = obs.loc[obs["bin_start"] >= start]
    require(
        len(target) == (phase.end - phase.start) * len(ZONE_IDS)
        and set(target["zone_id"]) == set(ZONE_IDS)
        and not bool(target.duplicated(subset=["bin_start", "zone_id"]).any())
        and not bool(target["calls_missing"].any())
        and bool((((target["bin_start"] - start).dt.total_seconds() % STEP_S) == 0).all()),
        "Final target bins must have complete, unique observations",
    )
    return RealData(tables, hashes | {"metadata": digest})


@dataclass(frozen=True, slots=True)
class Models:
    city: CityConfig
    values: Mapping[str, ZoneValueNetwork]
    config: DispatchConfig
    device: str


def load_models(
    pins: InputPins, arms: Sequence[str], device: str
) -> tuple[Models, CheckpointForecastProvider]:
    city = load_city_config(CITY_PATH)
    city_hash = compute_city_config_hash(city)
    config = load_dispatch_config(DISPATCH_PATH)
    tick = city.simulation_clock.tick_duration_s
    require(
        DURATION_S % (max(1, config.experiment.decision_interval_s // tick) * tick) == 0,
        "Decision stride must reach the exact 30-minute censoring time",
    )
    forecast = CheckpointForecastProvider.from_checkpoint_dir(pins.forecast.root, device=device)
    require(
        isinstance(forecast.model, GRUForecaster)
        and forecast.state.city_config_hash == city_hash
        and forecast.state.step_s == STEP_S,
        "Expected the compatible frozen GRU checkpoint",
    )
    values: dict[str, ZoneValueNetwork] = {}
    for arm in arms:
        value, meta = load_value_checkpoint(
            pins.checkpoints[arm].root, expected_city_config_hash=city_hash, device=device
        )
        expected_version = "rl_value_smdp_v2" if arm == "original" else "rl_value_smdp_v2.1"
        require(
            meta["model_version"] == expected_version
            and meta["forecast_model_version"] == forecast.model_version
            and RLValueConfig.model_validate(meta["rl_value_config"]) == config.rl_value
            and meta["train_seeds"] == list(TRAIN_SEEDS),
            f"{arm} differs from the expected D checkpoint family or original D configuration",
        )
        values[arm] = value
    return Models(city, values, config, device), forecast


def evaluate_cell(
    cell: Cell,
    models: Models,
    forecast: ForecastProvider,
) -> tuple[list[RunRow], list[PairRow]]:
    """Change only weights; share calls, seed, fleet, history, and forecast cache."""
    rows = [
        run_cell(
            cell, FixedModels(models.city, forecast, value, models.device), {arm: models.config}
        )[0][0]
        for arm, value in models.values.items()
    ]
    baseline = rows[0]
    require(baseline["arm"] == "original", "Original D v2 must be the paired control")
    pairs: list[PairRow] = []
    for run in rows[1:]:
        require(
            (baseline["calls_sha256"], baseline["call_count"])
            == (run["calls_sha256"], run["call_count"]),
            "Paired checkpoint runs consumed different calls",
        )
        deltas = {
            group: {
                name: val - ref if val is not None and ref is not None else None
                for name, val in metrics.items()
                for ref in (baseline["kpis"][group][name],)
            }
            for group, metrics in run["kpis"].items()
        }
        rides, paid = deltas["service"]["completed"], deltas["incentives"]["paid"]
        pairs.append(
            PairRow(
                **window_row(cell.window),
                fleet=cell.fleet,
                arm=run["arm"],
                calls_sha256=run["calls_sha256"],
                baseline_run_id=baseline["run_id"],
                treatment_run_id=run["run_id"],
                deltas=deltas,
                cost_per_incremental_completed_ride=paid / rides
                if paid is not None and rides is not None and rides > 0
                else None,
            )
        )
    return rows, pairs


def write_paired_csv(path: Path, pairs: Sequence[PairRow], runs: Sequence[SweepRunRow]) -> None:
    by_id = {run["run_id"]: run for run in runs}
    flat: list[dict[str, str | Scalar]] = []
    for pair in pairs:
        row: dict[str, str | Scalar] = {
            "scenario": pair["scenario"],
            "fleet": pair["fleet"],
            "seed": pair["seed"],
            "start_utc": pair["start_utc"],
            "end_utc": pair["end_utc"],
            "week": pair["week"],
            "calls_sha256": pair["calls_sha256"],
            "arm": pair["arm"],
            "baseline_run_id": pair["baseline_run_id"],
            "treatment_run_id": pair["treatment_run_id"],
            "cost_per_incremental_completed_ride": pair["cost_per_incremental_completed_ride"],
        }
        baseline = by_id[pair["baseline_run_id"]]
        candidate = by_id[pair["treatment_run_id"]]
        row["call_count"] = baseline["call_count"]
        for group, metrics in pair["deltas"].items():
            for metric, delta in metrics.items():
                row[f"original.{group}.{metric}"] = baseline["kpis"][group][metric]
                row[f"candidate.{group}.{metric}"] = candidate["kpis"][group][metric]
                row[f"delta.{group}.{metric}"] = delta
        flat.append(row)
    with path.open("x", newline="", encoding="utf-8") as handle:
        # Vehicle-level columns grow with fleet size; use keys from every stratum.
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for row in flat for k in row))
        )
        writer.writeheader()
        writer.writerows(flat)


def final_window_hash() -> str:
    return sha256_canonical_json([window_row(window) for window in FINAL.windows()])


def read_dev_receipt(path: Path) -> DevReceipt:
    dev = DevReceipt.model_validate(read_json(path))
    require(
        dev.arms == ARMS
        and dev.run_count == 720
        and dev.pair_count == 540
        and dev.eval_bins == (DEV.start, DEV.end)
        and dev.metric_rule == METRIC_RULE,
        "Freeze requires a completed full checkpoint development evaluation",
    )
    for name in (
        "windows.json",
        "call_streams.json",
        "runs.json",
        "pairs.json",
        "paired_metrics.csv",
        "summary.json",
    ):
        require(
            sha256_file(path.parent / name) == dev.artifact_sha256.get(name),
            f"Development artifact differs from manifest: {name}",
        )
    return dev


def freeze_final(args: argparse.Namespace) -> None:
    dev_path: Path = args.dev_manifest.resolve()
    final_root: Path = args.final_data_dir.resolve()
    require(
        dev_path.name == "manifest.json" and not dev_path.is_relative_to(final_root),
        "Use the completed development manifest outside the sealed final root",
    )
    dev = read_dev_receipt(dev_path)
    require(dev.inputs.code_sha256 == code_sha256(), "Code differs from the development evaluation")
    protocol = FrozenProtocol(
        version=1,
        cutoff=CUTOFF.isoformat(),
        dev_root=dev.data_root,
        dev_manifest=dev_path,
        dev_manifest_sha256=sha256_file(dev_path),
        final_root=final_root,
        final_metadata_sha256=args.final_metadata_sha256,
        selected=args.selected,
        inputs=dev.inputs,
        final_windows_sha256=final_window_hash(),
        fleets=FLEETS,
        demand_scale=DEMAND_SCALE,
        metric_rule=METRIC_RULE,
    )
    validate_protocol(protocol)
    output: Path = args.output
    require(output.suffix == ".json", "Use a JSON path for the frozen protocol")
    require(not output.exists() and not output.is_symlink(), "Protocol output already exists")
    require(
        not output.resolve().is_relative_to(protocol.final_root),
        "Protocol must be stored outside the sealed final root",
    )
    write_json(output, protocol.model_dump(mode="json"))
    print(f"Register this SHA-256 before final execution: {sha256_file(output)}  {output}")


def validate_protocol(protocol: FrozenProtocol) -> None:
    require(
        protocol.cutoff == CUTOFF.isoformat()
        and protocol.dev_root.name == "dev"
        and protocol.final_root.name == "final"
        and protocol.dev_root.is_absolute()
        and protocol.final_root.is_absolute()
        and protocol.dev_manifest.is_absolute()
        and not protocol.dev_manifest.is_relative_to(protocol.final_root)
        and protocol.final_windows_sha256 == final_window_hash()
        and protocol.fleets == FLEETS
        and protocol.demand_scale == DEMAND_SCALE
        and protocol.metric_rule == METRIC_RULE,
        "Frozen protocol does not match the canonical final plan",
    )
    for digest in (protocol.final_metadata_sha256, protocol.dev_manifest_sha256):
        require(
            len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
            "Expected a lowercase SHA-256 digest",
        )


def read_frozen_protocol(path: Path, expected_sha256: str) -> FrozenProtocol:
    path = path.resolve()
    require(path.suffix == ".json", "Use a JSON path for the frozen protocol")
    require(sha256_file(path) == expected_sha256, "Frozen protocol SHA-256 differs")
    protocol = FrozenProtocol.model_validate(read_json(path))
    validate_protocol(protocol)
    require(
        sha256_file(protocol.dev_manifest) == protocol.dev_manifest_sha256,
        "Development manifest differs from the frozen receipt",
    )
    dev = read_dev_receipt(protocol.dev_manifest)
    require(
        dev.data_root == protocol.dev_root and dev.inputs == protocol.inputs,
        "Frozen inputs differ from the completed development run",
    )
    return protocol


def evaluate(args: argparse.Namespace, phase: Phase, protocol: FrozenProtocol | None) -> None:
    require(torch.cuda.is_available(), "CUDA is required; no CPU fallback")
    torch.set_num_threads(1)
    arms: tuple[str, ...]
    if protocol is not None:
        root, arms, smoke = protocol.final_root, ("original", protocol.selected), False
        require(root.resolve() == root, "The frozen final root changed")
        checkpoint_roots = {
            arm: checkpoint.root for arm, checkpoint in protocol.inputs.checkpoints.items()
        }
        pins = input_pins(protocol.inputs.forecast.root, checkpoint_roots)
        require(pins == protocol.inputs, "Frozen checkpoint roots, bytes, config, or code differ")
    else:
        root, arms, smoke = args.nyc_data_dir.resolve(), ARMS, args.smoke
        checkpoint_roots = {arm: getattr(args, f"d_{arm}_dir") for arm in ARMS}
        pins = input_pins(args.checkpoint_dir, checkpoint_roots)
    output: Path = args.output_dir.resolve()
    require(
        not output.exists()
        and not output.is_relative_to(root)
        and not output.is_relative_to(root.parent / "final"),
        "Use a fresh output directory outside the data root",
    )
    evidence = {arm: training_evidence(arm, pins) for arm in WEEKS}
    require(
        len({row["schedule_sha256"] for row in evidence.values()}) == 1,
        "Training arms used different ordered scenario/seed/fleet schedules",
    )
    require(
        len({row["hyperparams_sha256"] for row in evidence.values()}) == 1,
        "Training arms used different hyperparameters",
    )
    models, forecast = load_models(pins, arms, args.device)
    placement = {"forecast": str(next(forecast.model.parameters()).device)} | {
        arm: str(next(value.parameters()).device) for arm, value in models.values.items()
    }
    device = torch.device(placement["forecast"])
    require(
        device.type == "cuda" and set(placement.values()) == {str(device)},
        f"Every model must reside on the same CUDA device: {placement}",
    )
    city_hash = compute_city_config_hash(models.city)
    data = load_view(root, phase, city_hash, protocol.final_metadata_sha256 if protocol else None)
    windows, fleets = (phase.windows()[:1], FLEETS[:1]) if smoke else (phase.windows(), FLEETS)
    guarded = RealModelGuardProvider(forecast, demand_scale=DEMAND_SCALE)
    runs: list[SweepRunRow] = []
    pairs: list[PairRow] = []
    streams = []
    for window in windows:
        calls, history = data.prepare(window, forecast.state, DEMAND_SCALE)
        ids = [call.call_id for call in calls]
        provider = _CachedForecastProvider(guarded, {})
        call_hash = sha256_canonical_json([call.model_dump() for call in calls])
        streams.append(
            dict(window_row(window))
            | {
                "call_ids": ids,
                "call_ids_sha256": sha256_canonical_json(ids),
                "calls_sha256": call_hash,
                "call_count": len(ids),
            }
        )
        for fleet in fleets:
            cell_runs, cell_pairs = evaluate_cell(
                Cell(window, fleet, calls, history), models, provider
            )
            require(
                all(run["calls_sha256"] == call_hash for run in cell_runs),
                "Run does not match the window call receipt",
            )
            runs.extend(SweepRunRow(**window_row(window), **run, fleet=fleet) for run in cell_runs)
            pairs.extend(cell_pairs)
    require(
        input_pins(pins.forecast.root, checkpoint_roots) == pins
        and all(
            sha256_file(root / ("metadata.json" if key == "metadata" else f"{key}.parquet"))
            == digest
            for key, digest in data.hashes.items()
        ),
        "Inputs changed during checkpoint evaluation",
    )
    if protocol is not None:
        require(
            sha256_file(args.frozen_protocol) == args.protocol_sha256,
            "Frozen protocol changed during evaluation",
        )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "windows.json", [window_row(window) for window in windows])
    write_json(output / "call_streams.json", streams)
    write_json(output / "runs.json", runs)
    write_json(output / "pairs.json", pairs)
    write_paired_csv(output / "paired_metrics.csv", pairs, runs)
    write_json(output / "summary.json", summarize(pairs))
    write_json(
        output / "manifest.json",
        {
            "split": phase.name,
            "eval_bins": [phase.start, phase.end],
            "smoke": smoke,
            "arms": arms,
            "policy": POLICY,
            "train_cutoff_utc": CUTOFF.isoformat(),
            "seeds": sorted({window.seed for window in windows}),
            "fleets": fleets,
            "duration_s": DURATION_S,
            "demand_scale": DEMAND_SCALE,
            "metric_rule": METRIC_RULE,
            "run_count": len(runs),
            "pair_count": len(pairs),
            "forecast_calls": guarded.call_count,
            "devices": placement,
            "gpu_name": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "git_sha": _git_sha(),
            "city_config_hash": city_hash,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "forecast_model_version": forecast.model_version,
            "dispatch_config": models.config.model_dump(),
            "data_root": str(root),
            "data_sha256": data.hashes,
            "inputs": pins.model_dump(mode="json"),
            "training_evidence": evidence,
            "frozen_protocol_sha256": args.protocol_sha256 if protocol else None,
            "artifact_sha256": {path.name: sha256_file(path) for path in sorted(output.iterdir())},
        },
    )
    print(f"Wrote {phase.name}: {len(runs)} runs and {len(pairs)} paired contrasts to {output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dev = commands.add_parser("dev", help="Compare all four checkpoints on development only")
    dev.add_argument("--checkpoint-dir", required=True, type=Path, help="Fixed GRU checkpoint")
    dev.add_argument("--nyc-data-dir", required=True, type=Path, help="Materialized dev view")
    for arm in ARMS:
        dev.add_argument(f"--d-{arm}-dir", required=True, type=Path)
    dev.add_argument(
        "--smoke", action="store_true", help="First dev window, fleet 3, all checkpoints"
    )
    freeze = commands.add_parser(
        "freeze-final", help="Pin the dev-selected arm without opening final data"
    )
    freeze.add_argument("--dev-manifest", required=True, type=Path)
    freeze.add_argument("--selected", required=True, choices=WEEKS)
    freeze.add_argument("--final-data-dir", required=True, type=Path)
    freeze.add_argument(
        "--final-metadata-sha256", required=True, help="Custodian-provided metadata digest"
    )
    freeze.add_argument("--output", required=True, type=Path)
    final = commands.add_parser("final", help="Score only the frozen candidate and original D v2")
    final.add_argument("--confirm-final", required=True, action="store_true")
    final.add_argument("--frozen-protocol", required=True, type=Path)
    final.add_argument("--protocol-sha256", required=True)
    for command in (dev, final):
        command.add_argument("--device", choices=("cuda",), default="cuda")
        command.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    match args.command:
        case "freeze-final":
            freeze_final(args)
        case "dev":
            evaluate(args, DEV, None)
        case "final":
            protocol = read_frozen_protocol(args.frozen_protocol, args.protocol_sha256)
            evaluate(args, FINAL, protocol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
