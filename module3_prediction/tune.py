"""Equal-budget validation-only hyperparameter tuning comparing LSTM vs GRU (V06)."""

from __future__ import annotations

import argparse
import itertools
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from common.errors import RunStatus
from common.features import FEATURE_SCHEMA_HASH
from common.ids_time import validate_run_id
from common.storage import read_yaml, sha256_file, write_json
from module3_prediction.dataset import load_preprocessed_splits
from module3_prediction.train import resolve_device, train_single_run
from scripts.pipeline_contract import RunManifest, build_stage_error_payload, write_run_manifest


def sample_hyperparameter_trials(
    search_space: dict[str, list[Any]],
    n_trials: int,
    *,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Deterministically sample identical hyperparameter candidates for LSTM & GRU."""
    keys = sorted(search_space.keys())
    all_combos = [
        dict(zip(keys, vals, strict=True))
        for vals in itertools.product(*(search_space[k] for k in keys))
    ]
    rng = random.Random(seed)
    rng.shuffle(all_combos)
    return all_combos[: min(n_trials, len(all_combos))]


def run_tuning(
    preprocessed_dir: Path | str,
    output_dir: Path | str,
    *,
    config_path: Path | str = "configs/prediction.yaml",
    device_str: str = "auto",
    seed: int = 42,
    n_trials: int | None = None,
    max_epochs_per_trial: int | None = None,
    run_id: str = "w1_tune_01",
) -> dict[str, Any]:
    """Run equal-budget tuning on TRAIN+VAL only (test split never inspected for selection)."""
    validate_run_id(run_id)
    cfg = read_yaml(config_path)
    tune_cfg = cfg.get("tuning", {})
    train_cfg = cfg.get("training", {})

    budget = int(n_trials if n_trials is not None else tune_cfg.get("equal_budget_trials", 8))
    max_ep = int(
        max_epochs_per_trial
        if max_epochs_per_trial is not None
        else tune_cfg.get("max_epochs_per_trial", 20)
    )
    patience = int(tune_cfg.get("early_stopping_patience", 4))
    candidates = sample_hyperparameter_trials(tune_cfg["search_space"], budget, seed=seed)

    device = resolve_device(device_str)
    splits = load_preprocessed_splits(preprocessed_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[dict[str, Any]]] = {"lstm": [], "gru": []}
    best_by_model: dict[str, dict[str, Any]] = {}

    for m_type in ("lstm", "gru"):
        for t_idx, hp in enumerate(candidates):
            res = train_single_run(
                splits,
                model_type=m_type,
                seed=seed,
                device=device,
                hidden_dim=int(hp.get("hidden_dim", 128)),
                num_layers=int(hp.get("num_layers", 2)),
                dropout=float(hp.get("dropout", 0.2)),
                output_activation=hp.get("output_activation", "softplus"),
                effective_history_steps=int(hp.get("effective_history_steps", 24)),
                batch_size=int(train_cfg.get("batch_size", 128)),
                max_epochs=max_ep,
                early_stopping_patience=patience,
                lr=float(hp.get("lr", 1e-3)),
                weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
                grad_clip_norm=float(train_cfg.get("grad_clip_norm", 1.0)),
                loss_name=str(train_cfg.get("loss", "smooth_l1")),
                output_dir=None,
            )
            results[m_type].append(
                {
                    "trial": t_idx,
                    "hyperparams": hp,
                    "best_epoch": res["best_epoch"],
                    "best_val_loss": res["best_val_loss"],
                    "val_overall": res["val_eval"]["overall"],
                }
            )
        best_trial = min(results[m_type], key=lambda item: float(item["val_overall"]["mae"]))
        best_by_model[m_type] = best_trial

    selected_family = min(
        best_by_model.keys(),
        key=lambda m: float(best_by_model[m]["val_overall"]["mae"]),
    )

    payload = {
        "run_id": run_id,
        "equal_budget_trials_per_model": len(candidates),
        "selection_metric": "validation_mae",
        "selected_model_family": selected_family,
        "best_by_model": best_by_model,
        "trials": results,
    }
    res_path = write_json(out / "tuning_results.json", payload)

    try:
        git_sha = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            or "unknown"
        )
    except Exception:
        git_sha = "unknown"

    manifest = RunManifest(
        run_id=run_id,
        stage="prediction_tune",
        status=RunStatus.SUCCEEDED,
        city_config_hash=splits.state.city_config_hash,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha=git_sha,
        master_seed=seed,
        model_version=selected_family,
        data_version=str(splits.split_summary.get("scaler_version", "standard_v1_train_only")),
        artifacts={"tuning_results": str(res_path)},
        artifact_hashes={"tuning_results": sha256_file(res_path)},
    )
    write_run_manifest(out, manifest)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tune LSTM vs GRU on validation split with equal budget."
    )
    parser.add_argument("--preprocessed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/prediction.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--max-epochs-per-trial", type=int, default=None)
    parser.add_argument("--run-id", default="w1_tune_01")
    args = parser.parse_args(argv)

    try:
        res = run_tuning(
            args.preprocessed_dir,
            args.output_dir,
            config_path=args.config,
            device_str=args.device,
            seed=args.seed,
            n_trials=args.n_trials,
            max_epochs_per_trial=args.max_epochs_per_trial,
            run_id=args.run_id,
        )
        print(
            {
                "selected_model_family": res["selected_model_family"],
                "best_by_model": res["best_by_model"],
            }
        )
        return 0
    except Exception as exc:
        fail_manifest = RunManifest(
            run_id=args.run_id,
            stage="prediction_tune",
            status=RunStatus.FAILED,
            city_config_hash="unknown",
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            git_sha="unknown",
            master_seed=args.seed,
            error_message=str(exc),
        )
        write_run_manifest(args.output_dir, fail_manifest)
        print(build_stage_error_payload("prediction_tune", exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
