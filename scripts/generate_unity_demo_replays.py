"""Generate paired 10-taxi closed-loop replay logs and demo_catalog.json for Unity 3D Live Demo.

Supports both:
- Full real NYC TLC 2025 mode (on tml-server with --nyc-data-dir outputs/nyc_real/full_data)
- Clean synthetic demand fallback (on Mac when --nyc-data-dir is omitted)

Never modifies checkpoints or module4_dispatch; strictly evaluates Policies D(v2), C, and A
on non-training evaluation seeds (default: seed 101).
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.errors import SchemaValidationError
from common.protocols import ForecastBatch, ForecastProvider
from common.spatial import CityConfig, compute_city_config_hash, load_city_config
from common.storage import write_json
from module3_prediction.predict import CheckpointForecastProvider
from module4_dispatch.policies import DispatchConfig, load_dispatch_config, rl_policy_types
from module4_dispatch.rl_value import load_value_checkpoint
from module4_dispatch.runner import (
    PolicyName,
    ScenarioName,
    default_scenario_spec,
    generate_scenario_calls,
    override_scenario_duration,
    run_closed_loop,
)
from scripts.run_experiments import (
    RealModelGuardProvider,
    _CachedForecastProvider,
    _NYCRealTestContext,
    make_closed_loop_history_builder,
)

DEFAULT_DEMO_SCENARIOS: tuple[ScenarioName, ...] = (
    "concentrated_demand",
    "normal",
    "rain",
    "obstacle",
)

DEFAULT_DEMO_POLICIES: tuple[PolicyName, ...] = (
    "D_rl_value_dispatch",
    "C_dynamic_incentive",
    "A_baseline",
)


def _repo_relative_posix(path: Path) -> str:
    """Return repo-relative POSIX path when under CWD, else POSIX path."""
    resolved = path.resolve()
    cwd = Path.cwd().resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return path.as_posix()


def generate_demo_replays(
    *,
    checkpoint_dir: Path | str = "outputs/nyc_real/full_train/checkpoints/gru_seed456",
    rl_checkpoint_dir: Path | str = "outputs/nyc_real/rl_value_v2",
    nyc_data_dir: Path | str | None = None,
    output_dir: Path | str = "outputs/unity_demo_10taxis",
    city_config_path: Path | str = "configs/city.yaml",
    dispatch_config_path: Path | str = "configs/dispatch.yaml",
    device: str = "cpu",
    num_taxis: int = 10,
    duration_s: int = 1800,
    seed: int = 101,
    nyc_demand_scale: float = 0.08,
    synthetic_demand_scale: float = 2.2,
    scenarios: tuple[ScenarioName, ...] = DEFAULT_DEMO_SCENARIOS,
    policies: tuple[PolicyName, ...] = DEFAULT_DEMO_POLICIES,
    run_id_prefix: str = "unity_demo_10taxis",
) -> dict[str, Any]:
    """Run closed-loop 10-taxi simulations and write demo_catalog.json."""
    if num_taxis <= 0:
        raise ValueError(f"num_taxis must be > 0, got {num_taxis}")
    if duration_s <= 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")

    city_cfg: CityConfig = load_city_config(city_config_path)
    city_hash = compute_city_config_hash(city_cfg)
    disp_cfg: DispatchConfig = load_dispatch_config(dispatch_config_path)

    raw_provider = CheckpointForecastProvider.from_checkpoint_dir(checkpoint_dir, device=device)
    nyc_ctx: _NYCRealTestContext | None = None
    if nyc_data_dir is not None:
        nyc_path = Path(nyc_data_dir)
        if not (nyc_path / "calls.parquet").exists():
            raise FileNotFoundError(
                f"NYC calls.parquet not found in '{nyc_path}'. "
                "Omit --nyc-data-dir for synthetic smoke mode, or run on tml-server."
            )
        nyc_ctx = _NYCRealTestContext(nyc_path, city_config_path)

    demand_scale = float(nyc_demand_scale) if nyc_ctx is not None else 1.0
    guard_provider = RealModelGuardProvider(raw_provider, demand_scale=demand_scale)

    need_rl = "D_rl_value_dispatch" in policies
    rl_net = None
    rl_meta: dict[str, Any] = {}
    if need_rl:
        rl_net, rl_meta = load_value_checkpoint(
            rl_checkpoint_dir,
            expected_city_config_hash=city_hash,
            expected_policy="D_rl_value_dispatch",
            network_type=rl_policy_types("D_rl_value_dispatch")[1],
            device=device,
        )
        train_seeds = set(int(s) for s in rl_meta.get("train_seeds", []))
        if seed in train_seeds:
            raise SchemaValidationError(
                f"Demo seed {seed} overlaps RL training seeds; use an eval seed (e.g. 101..110)."
            )

    out_root = Path(output_dir)
    replays_dir = out_root / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for scen_name in scenarios:
        cached_forecasts: dict[str, ForecastBatch] = {}
        if nyc_ctx is not None:
            spec, calls, hist_builder = nyc_ctx.select_window_and_calls(
                scen_name,
                seed=seed,
                duration_s=duration_s,
                demand_scale=demand_scale,
                num_taxis=num_taxis,
                state=guard_provider.state,
            )
            forecast_provider: ForecastProvider = _CachedForecastProvider(
                guard_provider, cached_forecasts
            )
        else:
            spec = default_scenario_spec(scen_name, num_taxis=num_taxis)
            spec = override_scenario_duration(spec, duration_s)
            if synthetic_demand_scale != 1.0:
                spec = dataclasses.replace(
                    spec,
                    call_rate_per_min=spec.call_rate_per_min * float(synthetic_demand_scale),
                )
            calls = generate_scenario_calls(city_cfg, spec, master_seed=seed)
            hist_builder = make_closed_loop_history_builder(spec, guard_provider.state)
            forecast_provider = _CachedForecastProvider(guard_provider, cached_forecasts)

        for pol in policies:
            run_id = f"{run_id_prefix}_{scen_name}_{pol[0]}_t{num_taxis}_s{seed}"[:64]
            replay_path = replays_dir / f"{scen_name}_{pol}_s{seed}.jsonl"
            res = run_closed_loop(
                city_config=city_cfg,
                scenario=spec,
                policy_name=pol,
                master_seed=seed,
                run_id=run_id,
                dispatch_config=disp_cfg,
                forecast_provider=forecast_provider,
                calls=calls,
                replay_output_path=replay_path,
                history_builder=hist_builder,
                value_network=rl_net if pol == "D_rl_value_dispatch" else None,
                device=device,
            )
            k = res.kpis
            is_default = scen_name == "concentrated_demand" and pol == "D_rl_value_dispatch"
            entries.append(
                {
                    "id": f"{scen_name}__{pol}",
                    "scenario": scen_name,
                    "policy": pol,
                    "num_taxis": num_taxis,
                    "duration_s": duration_s,
                    "seed": seed,
                    "path": _repo_relative_posix(replay_path),
                    "sha256": res.replay_sha256 or "",
                    "total_calls": int(k.total_calls),
                    "completed_calls": int(k.completed_calls),
                    "abandoned_count": int(k.abandoned_count),
                    "mean_wait_s": float(k.mean_wait_s or 0.0),
                    "unserved_rate": float(k.unserved_rate or 0.0),
                    "incentive_cost": float(k.incentive_cost),
                    "remaining_budget": float(res.remaining_budget),
                    "is_default": is_default,
                }
            )

    if entries and not any(e["is_default"] for e in entries):
        entries[0]["is_default"] = True

    default_entry = next((e for e in entries if e["is_default"]), entries[0] if entries else None)
    data_source = (
        str(nyc_ctx.meta.get("source", "nyc_tlc_yellow_2025"))
        if nyc_ctx is not None
        else "synthetic_fallback"
    )
    catalog: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "city_config_hash": city_hash,
        "num_taxis": num_taxis,
        "duration_s": duration_s,
        "seed": seed,
        "checkpoint_dir": str(checkpoint_dir),
        "rl_checkpoint_dir": str(rl_checkpoint_dir) if need_rl else None,
        "rl_model_version": rl_meta.get("model_version"),
        "forecast_model_version": raw_provider.model_version,
        "default_id": default_entry["id"] if default_entry is not None else None,
        "entries": entries,
    }
    catalog_path = write_json(out_root / "demo_catalog.json", catalog)
    catalog["catalog_path"] = _repo_relative_posix(catalog_path)
    return catalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 10-taxi multi-policy Unity demo replays and demo_catalog.json."
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="outputs/nyc_real/full_train/checkpoints/gru_seed456",
    )
    parser.add_argument(
        "--rl-checkpoint-dir",
        default="outputs/nyc_real/rl_value_v2",
    )
    parser.add_argument(
        "--nyc-data-dir",
        default=None,
        help=(
            "Optional real NYC data dir (e.g. outputs/nyc_real/full_data). "
            "Omit for synthetic fallback."
        ),
    )
    parser.add_argument("--output-dir", default="outputs/unity_demo_10taxis")
    parser.add_argument("--city-config", default="configs/city.yaml")
    parser.add_argument("--dispatch-config", default="configs/dispatch.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-taxis", type=int, default=10)
    parser.add_argument("--duration-s", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--nyc-demand-scale", type=float, default=0.08)
    parser.add_argument("--synthetic-demand-scale", type=float, default=2.2)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_DEMO_SCENARIOS),
        choices=[
            "normal",
            "concentrated_demand",
            "rain",
            "announced_event",
            "unannounced_event",
            "obstacle",
        ],
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=list(DEFAULT_DEMO_POLICIES),
        choices=[
            "A_baseline",
            "B_reposition_zero_bonus",
            "C_dynamic_incentive",
            "D_rl_value_dispatch",
        ],
    )
    parser.add_argument("--run-id-prefix", default="unity_demo_10taxis")
    args = parser.parse_args(argv)

    catalog = generate_demo_replays(
        checkpoint_dir=args.checkpoint_dir,
        rl_checkpoint_dir=args.rl_checkpoint_dir,
        nyc_data_dir=args.nyc_data_dir,
        output_dir=args.output_dir,
        city_config_path=args.city_config,
        dispatch_config_path=args.dispatch_config,
        device=args.device,
        num_taxis=args.num_taxis,
        duration_s=args.duration_s,
        seed=args.seed,
        nyc_demand_scale=args.nyc_demand_scale,
        synthetic_demand_scale=args.synthetic_demand_scale,
        scenarios=tuple(args.scenarios),  # type: ignore[arg-type]
        policies=tuple(args.policies),  # type: ignore[arg-type]
        run_id_prefix=args.run_id_prefix,
    )
    print(
        f"Generated {len(catalog['entries'])} Unity demo replays "
        f"(source={catalog['data_source']}, taxis={catalog['num_taxis']}, "
        f"duration_s={catalog['duration_s']}, catalog={catalog['catalog_path']}):"
    )
    for e in catalog["entries"]:
        star = "*" if e["is_default"] else " "
        print(
            f" {star} {e['scenario']:20s} | {e['policy']:20s} | "
            f"completed={e['completed_calls']:3d}/{e['total_calls']:3d} | "
            f"wait={e['mean_wait_s']:5.1f}s | unserved={e['unserved_rate']*100:5.1f}% | "
            f"cost={e['incentive_cost']:7.0f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
