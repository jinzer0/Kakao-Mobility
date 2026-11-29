"""Coordinator G3/G4 closed-loop experiment runner using W1 real CheckpointForecastProvider.

Runs paired multi-seed A/B/C policy comparisons across:
- 6 base scenarios x 10 seeds x Policies A/B/C
- Driver-response sensitivity sweep (none / low / medium / high)
- Supply sensitivity sweep (taxi_fleet_sizes: 2, 3, 5)
- Representative replay JSONL exports for Mac Unity visual verification

Strictly uses W1's trained CheckpointForecastProvider (is_test_fixture=False) and fails
closed if a fixture provider is detected or any run fails.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from common.errors import RunStatus, SchemaValidationError
from common.features import (
    FEATURE_SCHEMA_HASH,
    HISTORY_WINDOW_STEPS,
    NUM_FEATURES,
    NUM_ZONES,
)
from common.ids_time import parse_kst_timestamp
from common.protocols import ForecastBatch, ForecastProvider
from common.spatial import (
    ZONE_INDEX,
    CityConfig,
    compute_city_config_hash,
    load_city_config,
)
from common.storage import sha256_file, write_json
from module1_simulation.engine.world import TrafficWorld
from module2_preprocessing.pipeline import PreprocessingState
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.driver_response import SensitivityLevel
from module4_dispatch.metrics import DispatchKPIs, PairedComparisonResult, paired_difference_ci
from module4_dispatch.policies import DispatchConfig, load_dispatch_config
from module4_dispatch.runner import (
    PolicyName,
    ScenarioName,
    ScenarioSpec,
    SimulationRunResult,
    default_scenario_spec,
    generate_scenario_calls,
    override_scenario_duration,
    run_closed_loop,
)
from scripts.pipeline_contract import RunManifest, write_run_manifest

ALL_POLICIES: tuple[PolicyName, ...] = (
    "A_baseline",
    "B_reposition_zero_bonus",
    "C_dynamic_incentive",
)

# 4-connected neighbors on 3x3 grid for neighbor_calls_mean feature
_NEIGHBOR_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        nr * 3 + nc
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
        if 0 <= nr < 3 and 0 <= nc < 3
    )
    for r in range(3)
    for c in range(3)
)


class RealModelGuardProvider(ForecastProvider):
    """Wraps CheckpointForecastProvider and enforces non-fixture real model predictions."""

    def __init__(self, inner: CheckpointForecastProvider) -> None:
        self.inner = inner
        self.call_count = 0

    @property
    def state(self) -> PreprocessingState:
        return self.inner.state

    @property
    def model_version(self) -> str:
        return self.inner.model_version

    @property
    def data_version(self) -> str:
        return self.inner.data_version

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Any | None = None,
    ) -> ForecastBatch:
        batch = self.inner.predict(as_of, history, known_external=known_external)
        if batch.is_test_fixture:
            raise SchemaValidationError(
                "Fixture forecast detected during G3/G4 closed-loop execution"
            )
        self.call_count += 1
        return batch


def make_closed_loop_history_builder(
    scenario: ScenarioSpec,
    state: PreprocessingState,
) -> Callable[[datetime, TrafficWorld], np.ndarray[Any, np.dtype[np.float32]]]:
    """Build leak-free standardized [1, 24, 120] history tensors from TrafficWorld state.

    Uses strictly calls with requested_tick <= world.current_tick and scenario's known
    exogenous context (announced events, current rain, clock time). Unannounced events
    are NOT exposed before calls actually materialize in world.passengers.
    """
    step_s = state.step_s
    start_dt = parse_kst_timestamp(scenario.start_time)
    hotspot_idx = ZONE_INDEX[scenario.hotspot_zone]

    # Pre-window baseline counts per 5-min bin (before simulation start)
    # Reflects known steady-state rate before sim start (not future unannounced surges)
    base_rate_per_bin = scenario.call_rate_per_min * (step_s / 60.0)
    pre_counts = np.full(
        NUM_ZONES,
        base_rate_per_bin * (1.0 - scenario.hotspot_share) / float(NUM_ZONES - 1),
        dtype=np.float32,
    )
    if not scenario.unannounced_event:
        pre_counts[hotspot_idx] = float(base_rate_per_bin * scenario.hotspot_share)
    else:
        pre_counts[:] = float(base_rate_per_bin / float(NUM_ZONES))

    temp_default = float(state.train_medians.get("temp_c", 18.0))
    congestion_base = float(state.train_medians.get("traffic_congestion_idx", 0.35))
    if scenario.weather_rain_mm > 0.0:
        congestion_base = min(1.0, congestion_base + 0.25)
    elif scenario.speed_scale < 1.0:
        congestion_base = min(1.0, congestion_base + 0.15)

    holidays = set(state.holidays)

    def _build(as_of_dt: datetime, world: TrafficWorld) -> np.ndarray[Any, np.dtype[np.float32]]:
        current_tick = world.current_tick
        elapsed_s = max(0, int((as_of_dt - start_dt).total_seconds()))
        completed_sim_bins = elapsed_s // step_s

        # Aggregate strictly observed calls up to current_tick into 5-min bins
        sim_bin_counts = np.zeros((max(1, completed_sim_bins + 1), NUM_ZONES), dtype=np.float32)
        for pax in world.passengers.values():
            if pax.requested_tick <= current_tick:
                pax_elapsed_s = pax.requested_tick * world.clock.tick_duration_s
                b_idx = pax_elapsed_s // step_s
                if 0 <= b_idx < sim_bin_counts.shape[0]:
                    z_idx = ZONE_INDEX[pax.call_record.origin_zone_id]
                    sim_bin_counts[b_idx, z_idx] += 1.0

        # Build 24-step history ending at as_of_dt
        raw = np.zeros((1, HISTORY_WINDOW_STEPS, NUM_FEATURES), dtype=np.float32)
        series = np.zeros((HISTORY_WINDOW_STEPS, NUM_ZONES), dtype=np.float32)
        for h in range(HISTORY_WINDOW_STEPS):
            # h = HISTORY_WINDOW_STEPS - 1 is the most recent completed/current bin
            steps_back = HISTORY_WINDOW_STEPS - 1 - h
            sim_idx = completed_sim_bins - steps_back
            if sim_idx < 0:
                series[h] = pre_counts
            else:
                series[h] = sim_bin_counts[min(sim_idx, sim_bin_counts.shape[0] - 1)]

        for h in range(HISTORY_WINDOW_STEPS):
            steps_back = HISTORY_WINDOW_STEPS - 1 - h
            bin_dt = as_of_dt - timedelta(seconds=steps_back * step_s)
            counts_h = series[h]

            for z_idx in range(NUM_ZONES):
                base_col = z_idx * 12
                c_now = float(counts_h[z_idx])
                c_lag1 = float(series[h - 1, z_idx]) if h >= 1 else float(pre_counts[z_idx])
                c_lag3 = float(series[h - 3, z_idx]) if h >= 3 else float(pre_counts[z_idx])
                c_lag6 = float(series[h - 6, z_idx]) if h >= 6 else float(pre_counts[z_idx])
                c_lag12 = float(series[h - 12, z_idx]) if h >= 12 else float(pre_counts[z_idx])
                ma6 = float(np.mean(series[max(0, h - 5) : h + 1, z_idx]))
                ma12 = float(np.mean(series[max(0, h - 11) : h + 1, z_idx]))
                nbr_mean = float(np.mean([counts_h[n] for n in _NEIGHBOR_INDICES[z_idx]]))
                evt_int = 1.0 if (scenario.announced_event and z_idx == hotspot_idx) else 0.0

                raw[0, h, base_col + 0] = c_now
                raw[0, h, base_col + 1] = 0.0  # calls_missing
                raw[0, h, base_col + 2] = c_lag1
                raw[0, h, base_col + 3] = c_lag3
                raw[0, h, base_col + 4] = c_lag6
                raw[0, h, base_col + 5] = c_lag12
                raw[0, h, base_col + 6] = float(pre_counts[z_idx])  # calls_lag_288
                raw[0, h, base_col + 7] = float(pre_counts[z_idx])  # calls_lag_2016
                raw[0, h, base_col + 8] = ma6
                raw[0, h, base_col + 9] = ma12
                raw[0, h, base_col + 10] = nbr_mean
                raw[0, h, base_col + 11] = evt_int

            # Global features (indices 108..119)
            hour_f = bin_dt.hour + bin_dt.minute / 60.0
            dow_f = float(bin_dt.weekday())
            g_off = NUM_ZONES * 12
            raw[0, h, g_off + 0] = math.sin(2.0 * math.pi * hour_f / 24.0)
            raw[0, h, g_off + 1] = math.cos(2.0 * math.pi * hour_f / 24.0)
            raw[0, h, g_off + 2] = math.sin(2.0 * math.pi * dow_f / 7.0)
            raw[0, h, g_off + 3] = math.cos(2.0 * math.pi * dow_f / 7.0)
            raw[0, h, g_off + 4] = 1.0 if bin_dt.weekday() >= 5 else 0.0
            raw[0, h, g_off + 5] = 1.0 if bin_dt.date().isoformat() in holidays else 0.0
            raw[0, h, g_off + 6] = temp_default
            raw[0, h, g_off + 7] = float(scenario.weather_rain_mm)
            raw[0, h, g_off + 8] = 0.0  # weather_missing
            raw[0, h, g_off + 9] = congestion_base
            raw[0, h, g_off + 10] = 0.0  # traffic_missing
            raw[0, h, g_off + 11] = 0.0  # event_missing

        return state.transform_3d(raw)

    return _build


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _kpi_to_row(
    res: SimulationRunResult,
    *,
    sweep_group: str,
    sensitivity: str,
    num_taxis: int,
) -> dict[str, Any]:
    k = res.kpis
    return {
        "sweep_group": sweep_group,
        "run_id": res.run_id,
        "scenario": res.scenario_name,
        "sensitivity": sensitivity,
        "num_taxis": num_taxis,
        "policy": res.policy_name,
        "seed": res.master_seed,
        "total_calls": k.total_calls,
        "completed_count": k.completed_count,
        "boarded_count": k.boarded_count,
        "abandoned_count": k.abandoned_count,
        "unserved_at_end_count": k.unserved_at_end_count,
        "unserved_rate": k.unserved_rate,
        "mean_wait_s": k.mean_wait_s,
        "p95_wait_s": k.p95_wait_s,
        "wait_cap_s": k.wait_cap_s,
        "empty_distance_m": k.empty_distance_m,
        "occupied_distance_m": k.occupied_distance_m,
        "total_taxi_distance_m": k.total_taxi_distance_m,
        "empty_distance_ratio": k.empty_distance_ratio,
        "busy_utilization": k.busy_utilization,
        "occupied_utilization": k.occupied_utilization,
        "total_incentive_cost": k.total_incentive_cost,
        "incentive_payout_count": k.incentive_payout_count,
        "incentive_cancelled_count": k.incentive_cancelled_count,
        "driver_net_revenue_mean": k.driver_net_revenue_mean,
        "driver_net_revenue_std": k.driver_net_revenue_std,
        "remaining_budget": res.remaining_budget,
        "replay_path": str(res.replay_path) if res.replay_path else "",
        "replay_sha256": res.replay_sha256 or "",
    }


def _compute_paired_comparisons(
    by_policy: dict[PolicyName, list[DispatchKPIs]],
) -> dict[str, list[dict[str, Any]]]:
    pairs: list[tuple[str, PolicyName, PolicyName]] = [
        ("B_minus_A", "B_reposition_zero_bonus", "A_baseline"),
        ("C_minus_A", "C_dynamic_incentive", "A_baseline"),
        ("C_minus_B", "C_dynamic_incentive", "B_reposition_zero_bonus"),
    ]
    out: dict[str, list[dict[str, Any]]] = {}
    for label, treat, ctrl in pairs:
        if treat not in by_policy or ctrl not in by_policy:
            continue
        t_list = by_policy[treat]
        c_list = by_policy[ctrl]
        metrics: list[PairedComparisonResult] = [
            paired_difference_ci(
                [k.mean_wait_s for k in t_list],
                [k.mean_wait_s for k in c_list],
                metric_name="mean_wait_s",
            ),
            paired_difference_ci(
                [k.p95_wait_s for k in t_list],
                [k.p95_wait_s for k in c_list],
                metric_name="p95_wait_s",
            ),
            paired_difference_ci(
                [k.unserved_rate for k in t_list],
                [k.unserved_rate for k in c_list],
                metric_name="unserved_rate",
            ),
            paired_difference_ci(
                [float(k.completed_count) for k in t_list],
                [float(k.completed_count) for k in c_list],
                metric_name="completed_count",
            ),
            paired_difference_ci(
                [k.empty_distance_m for k in t_list],
                [k.empty_distance_m for k in c_list],
                metric_name="empty_distance_m",
            ),
            paired_difference_ci(
                [k.total_incentive_cost for k in t_list],
                [k.total_incentive_cost for k in c_list],
                metric_name="total_incentive_cost",
            ),
            paired_difference_ci(
                [k.driver_net_revenue_mean for k in t_list],
                [k.driver_net_revenue_mean for k in c_list],
                metric_name="driver_net_revenue_mean",
            ),
        ]
        out[label] = [dataclasses.asdict(m) for m in metrics]
    return out


def _aggregate_policy_group(kpis: Sequence[DispatchKPIs]) -> dict[str, Any]:
    def _mean(vals: list[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    def _std(vals: list[float]) -> float | None:
        return float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else None)

    waits = [k.mean_wait_s for k in kpis if k.mean_wait_s is not None]
    p95s = [k.p95_wait_s for k in kpis if k.p95_wait_s is not None]
    unserved = [k.unserved_rate for k in kpis if k.unserved_rate is not None]
    completed = [float(k.completed_count) for k in kpis]
    abandoned = [float(k.abandoned_count) for k in kpis]
    empty_d = [k.empty_distance_m for k in kpis]
    busy = [k.busy_utilization for k in kpis]
    cost = [k.total_incentive_cost for k in kpis]
    rev = [k.driver_net_revenue_mean for k in kpis]
    rev_std = [k.driver_net_revenue_std for k in kpis]

    return {
        "n_seeds": len(kpis),
        "mean_wait_s_mean": _mean(waits),
        "mean_wait_s_std": _std(waits),
        "p95_wait_s_mean": _mean(p95s),
        "unserved_rate_mean": _mean(unserved),
        "unserved_rate_std": _std(unserved),
        "completed_count_mean": _mean(completed),
        "abandoned_count_mean": _mean(abandoned),
        "empty_distance_m_mean": _mean(empty_d),
        "busy_utilization_mean": _mean(busy),
        "total_incentive_cost_mean": _mean(cost),
        "driver_net_revenue_mean": _mean(rev),
        "driver_net_revenue_std_mean": _mean(rev_std),
    }


def run_experiment_suite(
    *,
    checkpoint_dir: Path | str,
    city_config_path: Path | str = "configs/city.yaml",
    dispatch_config_path: Path | str = "configs/dispatch.yaml",
    output_dir: Path | str = "outputs/server/experiments",
    run_id: str = "g4_experiments",
    device: str = "cpu",
    scenarios: Sequence[ScenarioName] | None = None,
    seeds: Sequence[int] | None = None,
    duration_s: int | None = None,
    run_driver_sensitivity: bool = True,
    run_supply_sensitivity: bool = True,
    sensitivity_scenarios: Sequence[ScenarioName] = ("concentrated_demand", "rain"),
    replay_scenarios: Sequence[ScenarioName] = ("normal", "concentrated_demand", "rain"),
    replay_seed: int | None = None,
) -> dict[str, Any]:
    """Execute full G3/G4 experiment suite backed by W1's trained checkpoint."""
    city_cfg: CityConfig = load_city_config(city_config_path)
    city_hash = compute_city_config_hash(city_cfg)
    disp_cfg: DispatchConfig = load_dispatch_config(dispatch_config_path)

    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device=device)
    provider = RealModelGuardProvider(raw_provider)

    scen_list: list[ScenarioName] = list(scenarios or disp_cfg.experiment.scenarios)  # type: ignore[arg-type]
    seed_list: list[int] = list(seeds or disp_cfg.experiment.default_seeds)
    rep_seed = replay_seed if replay_seed is not None else seed_list[0]

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    replays_dir = out_root / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    base_summary: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}
    driver_sens_summary: dict[str, Any] = {}
    supply_sens_summary: dict[str, Any] = {}
    exported_replays: dict[str, dict[str, str]] = {}

    # 1. Base 6 scenarios x N seeds x A/B/C (at default medium sensitivity & 3 taxis)
    default_sens: SensitivityLevel = disp_cfg.driver_response.sensitivity
    for scen_name in scen_list:
        spec = default_scenario_spec(scen_name, num_taxis=3)
        if duration_s is not None:
            spec = override_scenario_duration(spec, duration_s)
        hist_builder = make_closed_loop_history_builder(spec, provider.state)
        by_pol: dict[PolicyName, list[DispatchKPIs]] = {p: [] for p in ALL_POLICIES}

        for seed in seed_list:
            calls = generate_scenario_calls(city_cfg, spec, master_seed=seed)
            for pol in ALL_POLICIES:
                rid = f"{run_id}_{scen_name}_{default_sens}_t3_{pol[0]}_s{seed}"[:64]
                rep_path: Path | None = None
                if scen_name in replay_scenarios and seed == rep_seed:
                    rep_path = replays_dir / f"{scen_name}_{pol}_s{seed}.jsonl"
                res = run_closed_loop(
                    city_config=city_cfg,
                    scenario=spec,
                    policy_name=pol,
                    master_seed=seed,
                    run_id=rid,
                    dispatch_config=disp_cfg,
                    forecast_provider=provider,
                    calls=calls,
                    replay_output_path=rep_path,
                    history_builder=hist_builder,
                )
                by_pol[pol].append(res.kpis)
                all_rows.append(
                    _kpi_to_row(
                        res,
                        sweep_group="base",
                        sensitivity=default_sens,
                        num_taxis=3,
                    )
                )
                if res.replay_path is not None and res.replay_sha256 is not None:
                    exported_replays[f"{scen_name}_{pol}_s{seed}"] = {
                        "run_id": rid,
                        "path": str(res.replay_path),
                        "sha256": res.replay_sha256,
                    }

        base_summary[scen_name] = {
            pol: _aggregate_policy_group(by_pol[pol]) for pol in ALL_POLICIES
        }
        paired_comparisons[f"{scen_name}:{default_sens}:t3"] = _compute_paired_comparisons(by_pol)

    # 2. Driver-response sensitivity sweep (none / low / medium / high)
    if run_driver_sensitivity:
        sens_levels: list[SensitivityLevel] = list(
            disp_cfg.experiment.sensitivity_sweeps.driver_sensitivity  # type: ignore[arg-type]
        )
        for scen_name in sensitivity_scenarios:
            if scen_name not in scen_list:
                continue
            spec = default_scenario_spec(scen_name, num_taxis=3)
            if duration_s is not None:
                spec = override_scenario_duration(spec, duration_s)
            hist_builder = make_closed_loop_history_builder(spec, provider.state)
            driver_sens_summary[scen_name] = {}
            for sens in sens_levels:
                sens_cfg = disp_cfg.model_copy(
                    update={
                        "driver_response": disp_cfg.driver_response.model_copy(
                            update={"sensitivity": sens}
                        )
                    }
                )
                by_pol = {p: [] for p in ALL_POLICIES}
                for seed in seed_list:
                    calls = generate_scenario_calls(city_cfg, spec, master_seed=seed)
                    for pol in ALL_POLICIES:
                        rid = f"{run_id}_drv_{scen_name}_{sens}_t3_{pol[0]}_s{seed}"[:64]
                        res = run_closed_loop(
                            city_config=city_cfg,
                            scenario=spec,
                            policy_name=pol,
                            master_seed=seed,
                            run_id=rid,
                            dispatch_config=sens_cfg,
                            forecast_provider=provider,
                            calls=calls,
                            replay_output_path=None,
                            history_builder=hist_builder,
                        )
                        by_pol[pol].append(res.kpis)
                        all_rows.append(
                            _kpi_to_row(
                                res,
                                sweep_group="driver_sensitivity",
                                sensitivity=sens,
                                num_taxis=3,
                            )
                        )
                driver_sens_summary[scen_name][sens] = {
                    "policies": {pol: _aggregate_policy_group(by_pol[pol]) for pol in ALL_POLICIES},
                    "paired": _compute_paired_comparisons(by_pol),
                }

    # 3. Supply sensitivity sweep (taxi_fleet_sizes: 2, 3, 5)
    if run_supply_sensitivity:
        fleet_sizes = list(disp_cfg.experiment.sensitivity_sweeps.taxi_fleet_sizes)
        for scen_name in sensitivity_scenarios:
            if scen_name not in scen_list:
                continue
            supply_sens_summary[scen_name] = {}
            for n_taxis in fleet_sizes:
                spec = default_scenario_spec(scen_name, num_taxis=n_taxis)
                if duration_s is not None:
                    spec = override_scenario_duration(spec, duration_s)
                hist_builder = make_closed_loop_history_builder(spec, provider.state)
                by_pol = {p: [] for p in ALL_POLICIES}
                for seed in seed_list:
                    calls = generate_scenario_calls(city_cfg, spec, master_seed=seed)
                    for pol in ALL_POLICIES:
                        rid = (
                            f"{run_id}_sup_{scen_name}_{default_sens}_t{n_taxis}_{pol[0]}_s{seed}"
                        )[:64]
                        res = run_closed_loop(
                            city_config=city_cfg,
                            scenario=spec,
                            policy_name=pol,
                            master_seed=seed,
                            run_id=rid,
                            dispatch_config=disp_cfg,
                            forecast_provider=provider,
                            calls=calls,
                            replay_output_path=None,
                            history_builder=hist_builder,
                        )
                        by_pol[pol].append(res.kpis)
                        all_rows.append(
                            _kpi_to_row(
                                res,
                                sweep_group="supply_sensitivity",
                                sensitivity=default_sens,
                                num_taxis=n_taxis,
                            )
                        )
                supply_sens_summary[scen_name][str(n_taxis)] = {
                    "policies": {pol: _aggregate_policy_group(by_pol[pol]) for pol in ALL_POLICIES},
                    "paired": _compute_paired_comparisons(by_pol),
                }

    if provider.call_count <= 0:
        raise SchemaValidationError("ForecastProvider was never invoked during experiment suite")

    # Write per-run CSV
    runs_csv = out_root / "per_run_metrics.csv"
    if all_rows:
        with runs_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    summary_payload: dict[str, Any] = {
        "run_id": run_id,
        "checkpoint_dir": str(checkpoint_dir),
        "model_version": provider.model_version,
        "data_version": provider.data_version,
        "city_config_hash": city_hash,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "forecast_provider_calls": provider.call_count,
        "is_test_fixture": False,
        "scenarios": scen_list,
        "seeds": seed_list,
        "base_summary": base_summary,
        "paired_comparisons": paired_comparisons,
        "driver_sensitivity": driver_sens_summary,
        "supply_sensitivity": supply_sens_summary,
        "exported_replays": exported_replays,
    }
    summary_json = write_json(out_root / "experiment_summary.json", summary_payload)
    paired_json = write_json(out_root / "paired_comparisons.json", paired_comparisons)

    artifacts = {
        "per_run_metrics": str(runs_csv),
        "experiment_summary": str(summary_json),
        "paired_comparisons": str(paired_json),
    }
    artifact_hashes = {
        "per_run_metrics": sha256_file(runs_csv),
        "experiment_summary": sha256_file(summary_json),
        "paired_comparisons": sha256_file(paired_json),
    }
    for rep_key, rep_info in exported_replays.items():
        artifacts[f"replay:{rep_key}"] = rep_info["path"]
        artifact_hashes[f"replay:{rep_key}"] = rep_info["sha256"]

    manifest = RunManifest(
        run_id=run_id,
        stage="g4_experiments",
        status=RunStatus.SUCCEEDED,
        city_config_hash=city_hash,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha=_git_sha(),
        master_seed=seed_list[0],
        policy_name="A_B_C_comparison",
        data_version=provider.data_version,
        model_version=provider.model_version,
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": device,
        },
        artifacts=artifacts,
        artifact_hashes=artifact_hashes,
    )
    write_run_manifest(out_root, manifest)
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run G3/G4 closed-loop A/B/C experiments with W1 trained checkpoint."
    )
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--city-config", default="configs/city.yaml")
    parser.add_argument("--dispatch-config", default="configs/dispatch.yaml")
    parser.add_argument("--output-dir", default="outputs/server/experiments")
    parser.add_argument("--run-id", default="g4_experiments")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--duration-s", type=int, default=None)
    parser.add_argument("--skip-driver-sensitivity", action="store_true")
    parser.add_argument("--skip-supply-sensitivity", action="store_true")
    parser.add_argument(
        "--replay-scenarios",
        nargs="+",
        default=["normal", "concentrated_demand", "rain"],
    )
    parser.add_argument("--replay-seed", type=int, default=None)
    args = parser.parse_args(argv)

    summary = run_experiment_suite(
        checkpoint_dir=args.checkpoint_dir,
        city_config_path=args.city_config,
        dispatch_config_path=args.dispatch_config,
        output_dir=args.output_dir,
        run_id=args.run_id,
        device=args.device,
        scenarios=args.scenarios,
        seeds=args.seeds,
        duration_s=args.duration_s,
        run_driver_sensitivity=not args.skip_driver_sensitivity,
        run_supply_sensitivity=not args.skip_supply_sensitivity,
        replay_scenarios=args.replay_scenarios,
        replay_seed=args.replay_seed,
    )
    print(
        f"G3/G4 experiments succeeded: run_id={summary['run_id']}, "
        f"model={summary['model_version']}, "
        f"provider_calls={summary['forecast_provider_calls']}, "
        f"replays={len(summary['exported_replays'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
