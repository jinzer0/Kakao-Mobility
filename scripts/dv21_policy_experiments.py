"""Paired, fixed-checkpoint Policy D v2 development sweep (no fit or test scoring).

Run from the checkout with `.venv/bin/python -m scripts.dv21_policy_experiments --help`.
"""
# The two-file experiment scope keeps its CLI, window adapter and report schema together.

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from statistics import mean
from typing import Final, TypedDict
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from common.errors import SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.ids_time import parse_kst_timestamp
from common.protocols import CallRecord, ForecastProvider
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, CityConfig, compute_city_config_hash, load_city_config
from common.storage import read_json, read_parquet, sha256_canonical_json, sha256_file, write_json
from module1_simulation.engine.world import TrafficWorld
from module2_preprocessing.pipeline import PreprocessingState, build_inference_tensor
from module3_prediction.models import GRUForecaster
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.metrics import DispatchKPIs, paired_difference_ci
from module4_dispatch.policies import DispatchConfig, load_dispatch_config
from module4_dispatch.rl_value import RLValueConfig, ZoneValueNetwork, load_value_checkpoint
from module4_dispatch.runner import (
    ScenarioName,
    default_scenario_spec,
    run_closed_loop,
)
from scripts.run_experiments import RealModelGuardProvider, _CachedForecastProvider, _git_sha

ORIGIN: Final = datetime(2025, 1, 6, 5, tzinfo=timezone.utc)
STEP_S: Final = 300
DURATION_S: Final = 1800
DEV_START: Final = 141120  # 2026-05-11 05:00 UTC
DEV_END: Final = 147168  # 2026-06-01 05:00 UTC
CONTEXT_START: Final = DEV_START - 9 * 288
SEEDS: Final = tuple(range(201, 211))
FLEETS: Final = (3, 5, 10)
NYC_TZ: Final = ZoneInfo("America/New_York")
SCENARIOS: Final[Mapping[ScenarioName, tuple[int, int, tuple[int, ...]]]] = {
    "normal": (13, 30, (0, 1, 2, 3, 4)),
    "concentrated_demand": (18, 0, (0, 1, 2, 3, 4)),
    "rain": (18, 0, (0, 1, 2, 3, 4)),
    "announced_event": (8, 30, (0, 1, 2, 3, 4)),
    "unannounced_event": (23, 0, (4, 5)),
    "obstacle": (17, 30, (0, 1, 2, 3, 4)),
}
ARMS: Final[Mapping[str, Mapping[str, float]]] = {
    "baseline": {},
    "aging_quad_1x": {"aging_quadratic_weight": 0.8},
    "aging_quad_1p25x": {"aging_quadratic_weight": 1.0},
    "aging_quad_1p5x": {"aging_quadratic_weight": 1.2},
    "matching_no_value": {"value_diff_clip": 0.0},
    "threshold_0p05": {"value_gate_threshold": 0.05},
    "threshold_0p045": {"value_gate_threshold": 0.045},
    "threshold_0p04": {"value_gate_threshold": 0.04},
    "incentive_1x": {"incentive_scale": 2000.0},
    "incentive_0p9x": {"incentive_scale": 1800.0},
    "incentive_0p8x": {"incentive_scale": 1600.0},
}
TABLES: Final = ("calls", "weather", "events", "traffic", "bin_observations")
HistoryBuilder = Callable[[datetime, TrafficWorld], np.ndarray]
Scalar = int | float | None
MetricGroup = dict[str, Scalar]
GroupedKPIs = dict[str, MetricGroup]


class SweepRLConfig(RLValueConfig):
    """Only this experiment may disable the matching addend with a zero-width clip."""

    value_diff_clip: float = Field(ge=0.0, default=1.0)


def arm_configs(base: DispatchConfig, arms: Sequence[str]) -> dict[str, DispatchConfig]:
    names = tuple(dict.fromkeys(("baseline", *arms)))
    return {
        name: base.model_copy(
            update={
                "rl_value": SweepRLConfig.model_validate(
                    base.rl_value.model_dump() | dict(ARMS[name])
                )
            }
        )
        for name in names
    }


def bin_time(index: int) -> datetime:
    return ORIGIN + timedelta(seconds=index * STEP_S)


@dataclass(frozen=True, slots=True)
class DevInterval:
    start_bin: int
    end_bin: int

    def __post_init__(self) -> None:
        if not DEV_START <= self.start_bin < self.end_bin <= DEV_END:
            raise SchemaValidationError(
                f"Development bounds must be within [{DEV_START},{DEV_END})"
            )
        if (self.end_bin - self.start_bin) * STEP_S < DURATION_S:
            raise SchemaValidationError("Development bounds must contain a full 30-minute window")


@dataclass(frozen=True, slots=True)
class Window:
    scenario: ScenarioName
    seed: int
    start: datetime

    @property
    def end(self) -> datetime:
        return self.start + timedelta(seconds=DURATION_S)

    @property
    def week(self) -> str:
        local = self.start.astimezone(NYC_TZ)
        return (local.date() - timedelta(days=local.weekday())).isoformat()


def select_windows(interval: DevInterval) -> list[Window]:
    """Spread seeds over eligible local-time anchors without looking at outcomes."""
    start, end = bin_time(interval.start_bin), bin_time(interval.end_bin)
    local = start.astimezone(NYC_TZ)
    first_day = local.replace(hour=0, minute=0, second=0)
    windows: list[Window] = []
    for scenario, (hour, minute, weekdays) in SCENARIOS.items():
        candidates = [
            day.replace(hour=hour, minute=minute).astimezone(timezone.utc)
            for offset in range((end.astimezone(NYC_TZ).date() - local.date()).days + 1)
            if (day := first_day + timedelta(days=offset)).weekday() in weekdays
        ]
        eligible = [
            t for t in candidates if start <= t and t + timedelta(seconds=DURATION_S) <= end
        ]
        if not eligible:
            raise SchemaValidationError(
                f"No full canonical {scenario} window in development bounds"
            )
        windows.extend(
            Window(scenario, seed, eligible[i * len(eligible) // len(SEEDS)])
            for i, seed in enumerate(SEEDS)
        )
    return windows


class RunRow(TypedDict):
    arm: str
    run_id: str
    calls_sha256: str
    call_count: int
    kpis: GroupedKPIs


class WindowRow(TypedDict):
    scenario: ScenarioName
    seed: int
    start_utc: str
    end_utc: str
    week: str


class SweepRunRow(RunRow, WindowRow):
    fleet: int


class PairRow(TypedDict):
    scenario: ScenarioName
    fleet: int
    seed: int
    start_utc: str
    end_utc: str
    week: str
    calls_sha256: str
    arm: str
    baseline_run_id: str
    treatment_run_id: str
    deltas: GroupedKPIs
    cost_per_incremental_completed_ride: float | None


class MetricSummary(TypedDict):
    weeks: dict[str, MetricGroup]
    undefined_pairs: int
    n_weeks: int
    mean_delta: float | None
    ci_95_low: float | None
    ci_95_high: float | None


class StratumSummary(TypedDict):
    arm: str
    scenario: ScenarioName
    fleet: int
    n_pairs: int
    metrics: dict[str, MetricSummary]
    incremental_completed_sum: float
    incremental_paid_sum: float
    cost_per_incremental_completed_ride: float | None


@dataclass(frozen=True, slots=True)
class Cell:
    window: Window
    fleet: int
    calls: tuple[CallRecord, ...]
    history: HistoryBuilder


@dataclass(frozen=True, slots=True)
class FixedModels:
    city: CityConfig
    forecast: ForecastProvider
    value: ZoneValueNetwork
    device: str


def kpi_groups(k: DispatchKPIs, world: TrafficWorld) -> GroupedKPIs:
    assigned = [
        (p.assigned_tick - p.requested_tick) * world.clock.tick_duration_s
        for p in world.passengers.values()
        if p.assigned_tick is not None
    ]
    return {
        "dispatch_latency": {
            "mean_s": k.mean_dispatch_time_s,
            "p95_s": k.p95_dispatch_time_s,
            "p99_s": float(np.percentile(assigned, 99)) if assigned else None,
            "assigned_count": len(assigned),
        },
        "boarded_wait": {
            "mean_s": k.mean_wait_s,
            "p95_s": k.p95_wait_s,
            "p99_s": k.p99_wait_s,
            "call_timeout_s": k.wait_cap_s,
        },
        "pickup_distance": {"mean_m": k.mean_pickup_distance_m, "p95_m": k.p95_pickup_distance_m},
        "empty_distance": {
            "empty_m": k.empty_distance_m,
            "reposition_empty_m": k.reposition_empty_distance_m,
            "total_m": k.total_taxi_distance_m,
            "deadhead_ratio": k.deadhead_ratio,
        },
        "service": {
            "total": k.total_calls,
            "boarded": k.boarded_count,
            "completed": k.completed_calls,
            "rejected": k.rejected_calls,
            "abandoned": k.abandoned_count,
            "censored_at_end": k.unserved_at_end_count,
            "unserved_rate": k.unserved_rate,
            "rejected_rate": k.rejected_calls / k.total_calls if k.total_calls else None,
            "abandoned_rate": k.abandoned_count / k.total_calls if k.total_calls else None,
        },
        "incentives": {
            "paid": k.incentive_cost,
            "reserved": k.incentive_reserved,
            "refunded": k.incentive_refunded,
            "payout_count": k.incentive_payout_count,
        },
        "driver_take_home": {
            "mean": k.driver_net_revenue_mean,
            "std": k.driver_net_revenue_std,
            **{f"vehicle:{vid}": v for vid, v in k.driver_net_revenues.items()},
        },
    }


def run_cell(
    cell: Cell, models: FixedModels, configs: Mapping[str, DispatchConfig]
) -> tuple[list[RunRow], list[PairRow]]:
    """Replay one exogenous call stream against independent worlds, baseline first."""
    window = cell.window
    start = window.start.astimezone(NYC_TZ)
    spec = replace(
        default_scenario_spec(window.scenario, num_taxis=cell.fleet),
        start_time=start.isoformat(),
        duration_s=DURATION_S,
    )
    call_hash = sha256_canonical_json([c.model_dump() for c in cell.calls])
    rows: list[RunRow] = []
    for arm, config in configs.items():
        world_at_history: TrafficWorld | None = None

        def observe(as_of: datetime, world: TrafficWorld) -> np.ndarray:
            # Keep a read-only reference; after the run it includes the last applied dispatch.
            nonlocal world_at_history
            world_at_history = world
            return cell.history(as_of, world)

        run_id = f"dv21_{window.scenario}_{cell.fleet}_{window.seed}_{arm}"
        result = run_closed_loop(
            city_config=models.city,
            scenario=spec,
            policy_name="D_rl_value_dispatch",
            master_seed=window.seed,
            run_id=run_id,
            dispatch_config=config,
            calls=cell.calls,
            forecast_provider=models.forecast,
            history_builder=observe,
            value_network=models.value,
            device=models.device,
        )
        if world_at_history is None or result.kpis.total_calls != len(cell.calls):
            raise SchemaValidationError(f"Missing world observations or calls in {run_id}")
        rows.append(
            {
                "arm": arm,
                "run_id": run_id,
                "calls_sha256": call_hash,
                "call_count": len(cell.calls),
                "kpis": kpi_groups(result.kpis, world_at_history),
            }
        )

    control = rows[0]
    pairs: list[PairRow] = []
    for row in rows[1:]:
        deltas = {
            group: {
                metric: value - ref if value is not None and ref is not None else None
                for metric, value in metrics.items()
                for ref in (control["kpis"][group][metric],)
            }
            for group, metrics in row["kpis"].items()
        }
        rides, paid = deltas["service"]["completed"], deltas["incentives"]["paid"]
        pairs.append(
            {
                "scenario": window.scenario,
                "fleet": cell.fleet,
                "seed": window.seed,
                "start_utc": window.start.isoformat(),
                "end_utc": window.end.isoformat(),
                "week": window.week,
                "calls_sha256": call_hash,
                "arm": row["arm"],
                "baseline_run_id": control["run_id"],
                "treatment_run_id": row["run_id"],
                "deltas": deltas,
                "cost_per_incremental_completed_ride": paid / rides
                if paid is not None and rides is not None and rides > 0
                else None,
            }
        )
    return rows, pairs


def summarize(pairs: Sequence[PairRow]) -> list[StratumSummary]:
    """Report paired week-block summaries and pointwise across-week intervals."""
    groups: dict[tuple[str, ScenarioName, int], list[PairRow]] = defaultdict(list)
    for pair in pairs:
        groups[pair["arm"], pair["scenario"], pair["fleet"]].append(pair)
    result: list[StratumSummary] = []
    for (arm, scenario, fleet), rows in groups.items():
        inc_paid = sum(row["deltas"]["incentives"]["paid"] or 0 for row in rows)
        inc_rides = sum(row["deltas"]["service"]["completed"] or 0 for row in rows)
        metrics: dict[str, MetricSummary] = {}
        for group, entries in rows[0]["deltas"].items():
            for metric in entries:
                by_week: dict[str, list[float]] = {row["week"]: [] for row in rows}
                for row in rows:
                    value = row["deltas"][group][metric]
                    if value is not None:
                        by_week[row["week"]].append(float(value))
                week_means = [mean(values) for values in by_week.values() if values]
                estimate = paired_difference_ci(
                    week_means, [0.0] * len(week_means), metric_name=f"{group}.{metric}"
                )
                metrics[estimate.metric_name] = {
                    "weeks": {
                        w: {"n": len(v), "mean_delta": mean(v) if v else None}
                        for w, v in by_week.items()
                    },
                    "undefined_pairs": len(rows) - sum(map(len, by_week.values())),
                    "n_weeks": estimate.n_pairs,
                    "mean_delta": estimate.mean_diff if week_means else None,
                    "ci_95_low": estimate.ci_95_low,
                    "ci_95_high": estimate.ci_95_high,
                }
        result.append(
            {
                "arm": arm,
                "scenario": scenario,
                "fleet": fleet,
                "n_pairs": len(rows),
                "metrics": metrics,
                "incremental_completed_sum": inc_rides,
                "incremental_paid_sum": inc_paid,
                "cost_per_incremental_completed_ride": inc_paid / inc_rides
                if inc_rides > 0
                else None,
            }
        )
    return result


@dataclass(frozen=True, slots=True)
class RealData:
    tables: Mapping[str, pd.DataFrame]
    hashes: Mapping[str, str]

    @classmethod
    def load(cls, path: Path, bounds: DevInterval, city_hash: str) -> RealData:
        """Reject historical or sealed bundles before opening any Parquet."""
        meta_path = path / "metadata.json"
        meta = read_json(meta_path)
        if meta.get("view_name") != "dev":
            raise SchemaValidationError("Expected a hashed development-only NYC bundle (dev view)")
        start, end = (parse_kst_timestamp(meta[f"{key}_time"]) for key in ("start", "end"))
        target_start, target_end = (
            parse_kst_timestamp(meta[f"target_{key}_time"]) for key in ("start", "end")
        )
        if (
            meta.get("source") not in ("nyc_tlc_yellow_2025_2026", "nyc_tlc_yellow_2025")
            or meta.get("is_synthetic") is not False
            or meta.get("step_s") != STEP_S
            or meta.get("city_config_hash") != city_hash
            or meta.get("feature_schema_hash") != FEATURE_SCHEMA_HASH
            or start != bin_time(CONTEXT_START)
            or target_start != bin_time(DEV_START)
            or not bin_time(bounds.end_bin) <= target_end == end == bin_time(DEV_END)
            or (end - start).total_seconds() != meta.get("num_bins", 0) * STEP_S
        ):
            raise SchemaValidationError(
                "Expected a hashed post-historical, development-only NYC bundle"
            )
        hashes = {key: sha256_file(path / f"{key}.parquet") for key in TABLES}
        if hashes != meta.get("file_hashes"):
            raise SchemaValidationError("NYC development table hashes differ from metadata")
        tables = {key: read_parquet(path / f"{key}.parquet") for key in TABLES}
        for key, column in (("calls", "requested_at"), ("bin_observations", "bin_start")):
            frame = tables[key]
            times = pd.to_datetime(frame[column], utc=True)
            if not bool(((times >= start) & (times < end)).all()):
                raise SchemaValidationError(f"{key} contains rows outside declared coverage")
            tables[key] = frame.loc[
                (times >= bin_time(bounds.start_bin) - timedelta(days=8))
                & (times < bin_time(bounds.end_bin))
            ].copy()
        obs = tables["bin_observations"]
        times = pd.to_datetime(obs["bin_start"], utc=True)
        selected = obs.loc[times >= bin_time(bounds.start_bin)].assign(bin_start=times)
        if (
            len(selected) != (bounds.end_bin - bounds.start_bin) * len(ZONE_IDS)
            or set(selected["zone_id"]) != set(ZONE_IDS)
            or bool(
                (
                    (selected["bin_start"] - bin_time(bounds.start_bin)).dt.total_seconds() % STEP_S
                    != 0
                ).any()
            )
            or bool(selected["calls_missing"].any())
            or bool(selected.duplicated(subset=["bin_start", "zone_id"]).any())
        ):
            raise SchemaValidationError("Development bins must have complete, unique observations")
        return cls(tables, hashes | {"metadata": sha256_file(meta_path)})

    def prepare(
        self, window: Window, state: PreprocessingState, demand_scale: float
    ) -> tuple[tuple[CallRecord, ...], HistoryBuilder]:
        raw = self.tables["calls"]
        times = pd.to_datetime(raw["requested_at"], utc=True)
        recent = raw.loc[(times >= window.start - timedelta(days=8)) & (times < window.end)]
        frame = raw.loc[(times >= window.start) & (times < window.end)].sort_values(
            ["requested_at", "call_id"]
        )
        if frame["call_id"].duplicated().any():
            raise SchemaValidationError(f"Duplicate calls in {window}")
        rng = KeyedRandomContext(
            master_seed=window.seed, namespace=f"nyc_thin_{window.scenario}"
        ).generator_for(vehicle_id="nyc_calls", decision_tick=0, event_type="subsample")
        if len(frame) and demand_scale < 1:
            keep = rng.random(len(frame)) < demand_scale
            if not np.any(keep):
                keep[0] = True
            frame = frame.loc[keep]
        calls = tuple(CallRecord.model_validate(row) for row in frame.to_dict("records"))
        if any(call.is_synthetic or call.is_test_fixture for call in calls):
            raise SchemaValidationError(f"Synthetic or fixture call in {window}")

        @cache
        def history(as_of: datetime) -> np.ndarray:
            return build_inference_tensor(
                as_of,
                recent,
                state=state,
                weather_df=self.tables["weather"],
                events_df=self.tables["events"],
                traffic_df=self.tables["traffic"],
                bin_observations_df=self.tables["bin_observations"],
            )

        return calls, lambda as_of, _world: history(as_of)


def write_policy_paired_csv(path: Path, pairs: Sequence[PairRow]) -> None:
    flat_pairs = [
        {key: val for key, val in row.items() if key != "deltas"}
        | {
            f"{group}.{metric}": val
            for group, metrics in row["deltas"].items()
            for metric, val in metrics.items()
        }
        for row in pairs
    ]
    if flat_pairs:
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=list(dict.fromkeys(key for row in flat_pairs for key in row))
            )
            writer.writeheader()
            writer.writerows(flat_pairs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint-dir", "rl-checkpoint-dir", "nyc-data-dir", "output-dir"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--dispatch-config", type=Path, default=Path("configs/dispatch.yaml"))
    parser.add_argument("--eval-start-bin", required=True, type=int)
    parser.add_argument("--eval-end-bin", required=True, type=int)
    parser.add_argument("--arm", required=True, nargs="+", choices=ARMS)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--nyc-demand-scale", type=float, default=0.08)
    parser.add_argument("--smoke", action="store_true", help="Run only the first window and fleet")
    args = parser.parse_args(argv)
    interval = DevInterval(args.eval_start_bin, args.eval_end_bin)
    windows = select_windows(interval)
    fleets = FLEETS[:1] if args.smoke else FLEETS
    if args.smoke:
        windows = windows[:1]
    if not math.isfinite(args.nyc_demand_scale) or not 0 < args.nyc_demand_scale <= 1:
        parser.error("--nyc-demand-scale must be finite and in (0,1]")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the real checkpoint sweep; no CPU fallback")
    torch.set_num_threads(1)
    checkpoint_files = {
        "gru_weights": args.checkpoint_dir / "checkpoint.pt",
        "gru_preprocessing": args.checkpoint_dir / "preprocessing_state.json",
        "d_weights": args.rl_checkpoint_dir / "value_net.pt",
        "d_metadata": args.rl_checkpoint_dir / "value_meta.json",
    }
    checkpoints = {key: sha256_file(path) for key, path in checkpoint_files.items()}
    dispatch_hash = sha256_file(args.dispatch_config)
    city = load_city_config("configs/city.yaml")
    city_hash = compute_city_config_hash(city)
    base = load_dispatch_config(args.dispatch_config)
    tick = city.simulation_clock.tick_duration_s
    if DURATION_S % (max(1, base.experiment.decision_interval_s // tick) * tick):
        raise SchemaValidationError("Decision stride must reach the exact 30-minute censoring time")
    forecast = CheckpointForecastProvider.from_checkpoint_dir(
        args.checkpoint_dir, device=args.device
    )
    value, meta = load_value_checkpoint(
        args.rl_checkpoint_dir, expected_city_config_hash=city_hash, device=args.device
    )
    if (
        not isinstance(forecast.model, GRUForecaster)
        or forecast.state.city_config_hash != city_hash
        or forecast.state.step_s != STEP_S
        or meta.get("model_version") != "rl_value_smdp_v2"
        or meta.get("forecast_model_version", forecast.model_version) != forecast.model_version
        or not meta.get("train_seeds")
        or set(SEEDS).intersection(meta["train_seeds"])
        or RLValueConfig.model_validate(meta["rl_value_config"]) != base.rl_value
        or any(
            getattr(base.rl_value, key) != expected
            for key, expected in ARMS["aging_quad_1x"].items()
            | ARMS["threshold_0p05"].items()
            | ARMS["incentive_1x"].items()
            | {"value_diff_clip": 1.0}.items()
        )
    ):
        raise SchemaValidationError(
            "Expected compatible fixed GRU and canonical D v2 checkpoint/config"
        )
    placement = {
        "forecast": str(next(forecast.model.parameters()).device),
        "value": str(next(value.parameters()).device),
    }
    if any(torch.device(device).type != "cuda" for device in placement.values()):
        raise SchemaValidationError(f"Both checkpoints must be on CUDA, got {placement}")
    configs = arm_configs(base, args.arm)
    data = RealData.load(args.nyc_data_dir, interval, city_hash)
    output: Path = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    guarded = RealModelGuardProvider(forecast, demand_scale=args.nyc_demand_scale)
    all_pairs: list[PairRow] = []
    all_runs: list[SweepRunRow] = []
    window_rows: list[WindowRow] = [
        {
            "scenario": w.scenario,
            "seed": w.seed,
            "week": w.week,
            "start_utc": w.start.isoformat(),
            "end_utc": w.end.isoformat(),
        }
        for w in windows
    ]
    window_path = write_json(output / "windows.json", window_rows)
    for window, window_row in zip(windows, window_rows, strict=True):
        calls, history = data.prepare(window, forecast.state, args.nyc_demand_scale)
        models = FixedModels(city, _CachedForecastProvider(guarded, {}), value, args.device)
        for fleet in fleets:
            runs, pairs = run_cell(Cell(window, fleet, calls, history), models, configs)
            all_runs.extend(SweepRunRow(**window_row, **row, fleet=fleet) for row in runs)
            all_pairs.extend(pairs)
    if (
        any(sha256_file(path) != checkpoints[key] for key, path in checkpoint_files.items())
        or sha256_file(args.dispatch_config) != dispatch_hash
    ):
        raise SchemaValidationError("Fixed checkpoint or dispatch configuration bytes changed")
    write_json(output / "runs.json", all_runs)
    write_json(output / "pairs.json", all_pairs)
    write_policy_paired_csv(output / "paired_metrics.csv", all_pairs)
    write_json(output / "summary.json", summarize(all_pairs))
    write_json(
        output / "manifest.json",
        {
            "split": "development",
            "eval_bins": [interval.start_bin, interval.end_bin],
            "seeds": sorted({window.seed for window in windows}),
            "fleets": fleets,
            "smoke": args.smoke,
            "duration_s": DURATION_S,
            "git_sha": _git_sha(),
            "script_sha256": sha256_file(Path(__file__)),
            "city_config_hash": city_hash,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "devices": placement,
            "forecast_model_version": forecast.model_version,
            "d_model_version": meta["model_version"],
            "d_train_seeds": meta["train_seeds"],
            "forecast_calls": guarded.call_count,
            "demand_scale": args.nyc_demand_scale,
            "data_sha256": data.hashes,
            "windows_sha256": sha256_file(window_path),
            "checkpoint_sha256": checkpoints,
            "dispatch_config_sha256": dispatch_hash,
            "arm_configs": {name: cfg.model_dump() for name, cfg in configs.items()},
            "run_count": len(all_runs),
            "pair_count": len(all_pairs),
        },
    )
    print(f"Wrote {len(all_runs)} runs and {len(all_pairs)} paired contrasts to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
