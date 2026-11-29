"""Multi-seed LSTM & GRU training, baseline comparison, validation selection, and export."""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from common.errors import RunStatus, SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.ids_time import validate_run_id
from common.protocols import ForecastBatch
from common.spatial import ZONE_IDS
from common.storage import read_yaml, sha256_file, write_json, write_parquet
from module3_prediction.baselines import (
    HistoricalSeasonalMeanBaseline,
    LastWeekSameTimeBaseline,
    PersistenceBaseline,
)
from module3_prediction.dataset import (
    LoadedSplits,
    extract_event_active_mask,
    load_preprocessed_splits,
    make_dataloaders,
)
from module3_prediction.evaluate import evaluate_predictions, generate_evaluation_plots
from module3_prediction.models import OutputActivation, build_model
from scripts.pipeline_contract import RunManifest, build_stage_error_payload, write_run_manifest


def resolve_device(requested: str) -> torch.device:
    """Resolve auto|cuda|mps|cpu device cleanly."""
    req = requested.lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if req == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    return torch.device(req)


def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loss_fn(name: str) -> nn.Module:
    key = name.lower().strip()
    if key == "mse":
        return nn.MSELoss()
    if key == "mae":
        return nn.L1Loss()
    if key == "smooth_l1":
        return nn.SmoothL1Loss(beta=1.0)
    raise SchemaValidationError(f"Unsupported loss function: {name!r}")


@torch.no_grad()
def predict_model_array(
    model: nn.Module,
    x_arr: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched forward pass and return non-negative finite float32 [B, 6, 9]."""
    model.eval()
    preds_list: list[np.ndarray] = []
    for start in range(0, len(x_arr), batch_size):
        xb = torch.from_numpy(x_arr[start : start + batch_size]).to(device)
        yb = model(xb).detach().cpu().numpy()
        preds_list.append(np.maximum(yb, 0.0))
    if not preds_list:
        return np.empty((0, 6, 9), dtype=np.float32)
    out = np.concatenate(preds_list, axis=0).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise SchemaValidationError("Non-finite prediction produced during evaluation")
    return out


def train_single_run(
    splits: LoadedSplits,
    *,
    model_type: str,
    seed: int,
    device: torch.device,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    output_activation: OutputActivation = "softplus",
    effective_history_steps: int = 24,
    batch_size: int = 128,
    max_epochs: int = 30,
    early_stopping_patience: int = 6,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
    loss_name: str = "smooth_l1",
    num_workers: int = 0,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Train one (model_type, seed) run with early stopping on validation loss."""
    set_reproducible_seed(seed)
    train_loader, val_loader, _ = make_dataloaders(
        splits, batch_size=batch_size, num_workers=num_workers, seed=seed
    )

    model = build_model(
        model_type,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        output_activation=output_activation,
        effective_history_steps=effective_history_steps,
    ).to(device)

    criterion = _loss_fn(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_epochs, 1))

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    patience_counter = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            bs = int(xb.shape[0])
            train_loss_sum += float(loss.item()) * bs
            train_n += bs
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                bs = int(xb.shape[0])
                val_loss_sum += float(loss.item()) * bs
                val_n += bs

        tr_loss = train_loss_sum / max(train_n, 1)
        va_loss = val_loss_sum / max(val_n, 1)
        history.append({"epoch": float(epoch), "train_loss": tr_loss, "val_loss": va_loss})

        if va_loss < best_val_loss - 1e-7:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    model.to(device)

    val_pred = predict_model_array(model, splits.X_val, device, batch_size=batch_size)
    test_pred = predict_model_array(model, splits.X_test, device, batch_size=batch_size)

    ev_val = extract_event_active_mask(splits.X_val, splits.state)
    ev_test = extract_event_active_mask(splits.X_test, splits.state)

    val_eval = evaluate_predictions(
        splits.y_val,
        val_pred,
        issued_at=splits.issued_at_val,
        event_active_mask=ev_val,
        timezone=splits.state.timezone,
    )
    test_eval = evaluate_predictions(
        splits.y_test,
        test_pred,
        issued_at=splits.issued_at_test,
        event_active_mask=ev_test,
        timezone=splits.state.timezone,
    )

    model_version = f"{model_type.lower()}_h{hidden_dim}_l{num_layers}_seed{seed}"
    data_version = str(splits.split_summary.get("scaler_version", "standard_v1_train_only"))
    repro_info = {
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": str(torch.backends.cudnn.version())
        if torch.backends.cudnn.is_available()
        else None,
        "device_used": str(device),
        "seed": seed,
    }

    saved_paths: dict[str, str] = {}
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_payload = {
            "model_version": model_version,
            "data_version": data_version,
            "feature_schema_hash": FEATURE_SCHEMA_HASH,
            "model_config": {
                "model_type": model_type.lower(),
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
                "output_activation": output_activation,
                "effective_history_steps": effective_history_steps,
            },
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "reproducibility": repro_info,
            "model_state_dict": best_state_dict,
        }
        ckpt_path = output_dir / "checkpoint.pt"
        torch.save(ckpt_payload, ckpt_path)
        state_path = write_json(output_dir / "preprocessing_state.json", splits.state.to_dict())
        hist_path = write_json(output_dir / "training_history.json", {"epochs": history})
        val_m_path = write_json(output_dir / "val_metrics.json", val_eval)
        test_m_path = write_json(output_dir / "test_metrics.json", test_eval)

        val_batch = ForecastBatch(
            issued_at=splits.issued_at_val,
            predictions=val_pred.astype(np.float64).tolist(),
            step_s=splits.state.step_s,
            zone_order=list(ZONE_IDS),
            model_version=model_version,
            data_version=data_version,
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            is_test_fixture=False,
        )
        test_batch = ForecastBatch(
            issued_at=splits.issued_at_test,
            predictions=test_pred.astype(np.float64).tolist(),
            step_s=splits.state.step_s,
            zone_order=list(ZONE_IDS),
            model_version=model_version,
            data_version=data_version,
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            is_test_fixture=False,
        )
        val_pq = write_parquet(output_dir / "predictions_val.parquet", val_batch.to_long_frame())
        test_pq = write_parquet(output_dir / "predictions_test.parquet", test_batch.to_long_frame())
        saved_paths = {
            "checkpoint": str(ckpt_path),
            "preprocessing_state": str(state_path),
            "training_history": str(hist_path),
            "val_metrics": str(val_m_path),
            "test_metrics": str(test_m_path),
            "predictions_val": str(val_pq),
            "predictions_test": str(test_pq),
        }

    return {
        "model_type": model_type.lower(),
        "model_version": model_version,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "val_eval": val_eval,
        "test_eval": test_eval,
        "val_pred": val_pred,
        "test_pred": test_pred,
        "reproducibility": repro_info,
        "paths": saved_paths,
    }


def _aggregate_seed_metrics(runs: list[dict[str, Any]], split_key: str) -> dict[str, Any]:
    maes = [float(r[split_key]["overall"]["mae"]) for r in runs]
    rmses = [float(r[split_key]["overall"]["rmse"]) for r in runs]
    wapes = [
        float(r[split_key]["overall"]["wape"])
        for r in runs
        if r[split_key]["overall"]["wape"] is not None
    ]
    mapes = [
        float(r[split_key]["overall"]["mape"])
        for r in runs
        if r[split_key]["overall"]["mape"] is not None
    ]
    return {
        "n_seeds": len(runs),
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes)),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses)),
        "wape_mean": float(np.mean(wapes)) if wapes else None,
        "mape_mean": float(np.mean(mapes)) if mapes else None,
    }


def run_training_suite(
    preprocessed_dir: Path | str,
    output_dir: Path | str,
    *,
    config_path: Path | str = "configs/prediction.yaml",
    model_types: Sequence[str] = ("lstm", "gru"),
    seeds: Sequence[int] | None = None,
    device_str: str = "auto",
    run_id: str = "w1_train_01",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train baselines + multi-seed LSTM/GRU, select best on val, export artifacts."""
    validate_run_id(run_id)
    cfg = read_yaml(config_path)
    ov = overrides or {}
    used_seeds = [
        int(s) for s in (seeds if seeds is not None else cfg.get("seeds", [42, 123, 456]))
    ]
    if len(used_seeds) < 1:
        raise SchemaValidationError("At least one seed is required")

    device = resolve_device(device_str)
    splits = load_preprocessed_splits(preprocessed_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    m_cfg = {**cfg.get("model_defaults", {}), **ov.get("model", {})}
    t_cfg = {**cfg.get("training", {}), **ov.get("training", {})}

    # 1. Fit & evaluate all 3 Baselines (using TRAIN ONLY for seasonal mean)
    pers = PersistenceBaseline(splits.state)
    lw_lookup = (
        {bs: splits.targets_2d[i] for i, bs in enumerate(splits.bin_starts)}
        if len(splits.bin_starts) == len(splits.targets_2d)
        else None
    )
    lw = LastWeekSameTimeBaseline(splits.state, historical_targets_by_bin_start=lw_lookup)
    seas = HistoricalSeasonalMeanBaseline.fit_on_train(
        splits.y_train,
        splits.issued_at_train,
        step_s=splits.state.step_s,
        timezone=splits.state.timezone,
    )

    ev_val = extract_event_active_mask(splits.X_val, splits.state)
    ev_test = extract_event_active_mask(splits.X_test, splits.state)

    baseline_results: dict[str, Any] = {}
    test_preds_for_plot: dict[str, np.ndarray] = {}
    test_evals_for_plot: dict[str, dict[str, Any]] = {}

    for b_name, b_model in (
        ("persistence", pers),
        ("last_week", lw),
        ("seasonal_mean", seas),
    ):
        vp = b_model.predict_batch_array(splits.X_val, issued_at=splits.issued_at_val)
        tp = b_model.predict_batch_array(splits.X_test, issued_at=splits.issued_at_test)
        ve = evaluate_predictions(
            splits.y_val,
            vp,
            issued_at=splits.issued_at_val,
            event_active_mask=ev_val,
            timezone=splits.state.timezone,
        )
        te = evaluate_predictions(
            splits.y_test,
            tp,
            issued_at=splits.issued_at_test,
            event_active_mask=ev_test,
            timezone=splits.state.timezone,
        )
        baseline_results[b_name] = {"val": ve, "test": te}
        test_preds_for_plot[b_name] = tp
        test_evals_for_plot[b_name] = te

    # 2. Multi-seed training for LSTM and/or GRU
    model_runs: dict[str, list[dict[str, Any]]] = {}
    for m_type in model_types:
        runs_for_type: list[dict[str, Any]] = []
        for s in used_seeds:
            run_dir = out / "checkpoints" / f"{m_type.lower()}_seed{s}"
            res = train_single_run(
                splits,
                model_type=m_type,
                seed=s,
                device=device,
                hidden_dim=int(m_cfg.get("hidden_dim", 128)),
                num_layers=int(m_cfg.get("num_layers", 2)),
                dropout=float(m_cfg.get("dropout", 0.2)),
                output_activation=m_cfg.get("output_activation", "softplus"),
                effective_history_steps=int(m_cfg.get("effective_history_steps", 24)),
                batch_size=int(t_cfg.get("batch_size", 128)),
                max_epochs=int(t_cfg.get("max_epochs", 30)),
                early_stopping_patience=int(t_cfg.get("early_stopping_patience", 6)),
                lr=float(t_cfg.get("lr", 1e-3)),
                weight_decay=float(t_cfg.get("weight_decay", 1e-4)),
                grad_clip_norm=float(t_cfg.get("grad_clip_norm", 1.0)),
                loss_name=str(t_cfg.get("loss", "smooth_l1")),
                num_workers=int(t_cfg.get("num_workers", 0)),
                output_dir=run_dir,
            )
            runs_for_type.append(res)
        model_runs[m_type.lower()] = runs_for_type

    # 3. Aggregate across seeds & select best model family + best seed STRICTLY ON VALIDATION
    model_aggregates: dict[str, Any] = {}
    best_family = ""
    best_family_val_mae = float("inf")
    best_checkpoint_dir = ""

    for m_type, runs_for_type in model_runs.items():
        val_agg = _aggregate_seed_metrics(runs_for_type, "val_eval")
        test_agg = _aggregate_seed_metrics(runs_for_type, "test_eval")
        model_aggregates[m_type] = {"val": val_agg, "test": test_agg}
        best_seed_run = min(runs_for_type, key=lambda r: float(r["val_eval"]["overall"]["mae"]))
        test_preds_for_plot[m_type.upper()] = best_seed_run["test_pred"]
        test_evals_for_plot[m_type.upper()] = best_seed_run["test_eval"]
        if val_agg["mae_mean"] < best_family_val_mae:
            best_family_val_mae = val_agg["mae_mean"]
            best_family = m_type
            best_checkpoint_dir = str(out / "checkpoints" / f"{m_type}_seed{best_seed_run['seed']}")

    # 4. Generate evaluation figures
    best_plot_key = (
        best_family.upper()
        if best_family.upper() in test_evals_for_plot
        else next(iter(test_evals_for_plot))
    )
    figure_paths = generate_evaluation_plots(
        out / "figures",
        y_true=splits.y_test,
        model_preds=test_preds_for_plot,
        model_evals=test_evals_for_plot,
        best_model_name=best_plot_key,
        issued_at=splits.issued_at_test,
        timezone=splits.state.timezone,
    )

    summary = {
        "run_id": run_id,
        "device": str(device),
        "seeds": used_seeds,
        "selection_rule": (
            "minimum mean validation MAE across seeds (test split untouched during selection)"
        ),
        "selected_model_family": best_family,
        "best_checkpoint_dir": best_checkpoint_dir,
        "baselines": {
            k: {"val_overall": v["val"]["overall"], "test_overall": v["test"]["overall"]}
            for k, v in baseline_results.items()
        },
        "models": model_aggregates,
        "figures": figure_paths,
        "city_config_hash": splits.state.city_config_hash,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
    }
    summary_path = write_json(out / "summary.json", summary)
    baselines_path = write_json(out / "baseline_metrics.json", baseline_results)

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
        stage="prediction_train",
        status=RunStatus.SUCCEEDED,
        city_config_hash=splits.state.city_config_hash,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha=git_sha,
        master_seed=used_seeds[0],
        model_version=best_family,
        data_version=str(splits.split_summary.get("scaler_version", "standard_v1_train_only")),
        environment={
            "torch": str(torch.__version__),
            "device": str(device),
            "cuda": str(torch.version.cuda),
        },
        artifacts={
            "summary": str(summary_path),
            "baseline_metrics": str(baselines_path),
            "best_checkpoint_dir": best_checkpoint_dir,
        },
        artifact_hashes={
            "summary": sha256_file(summary_path),
            "baseline_metrics": sha256_file(baselines_path),
        },
    )
    write_run_manifest(out, manifest)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate multi-seed LSTM/GRU and baselines."
    )
    parser.add_argument("--preprocessed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/prediction.yaml")
    parser.add_argument("--model-type", choices=["lstm", "gru", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--run-id", default="w1_train_01")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--output-activation", choices=["softplus", "relu"], default=None)
    parser.add_argument("--loss", choices=["smooth_l1", "mse", "mae"], default=None)
    args = parser.parse_args(argv)

    model_types = ("lstm", "gru") if args.model_type == "both" else (args.model_type,)
    overrides: dict[str, Any] = {"model": {}, "training": {}}
    if args.max_epochs is not None:
        overrides["training"]["max_epochs"] = args.max_epochs
    if args.batch_size is not None:
        overrides["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["training"]["lr"] = args.lr
    if args.loss is not None:
        overrides["training"]["loss"] = args.loss
    if args.hidden_dim is not None:
        overrides["model"]["hidden_dim"] = args.hidden_dim
    if args.num_layers is not None:
        overrides["model"]["num_layers"] = args.num_layers
    if args.dropout is not None:
        overrides["model"]["dropout"] = args.dropout
    if args.output_activation is not None:
        overrides["model"]["output_activation"] = args.output_activation

    try:
        summary = run_training_suite(
            args.preprocessed_dir,
            args.output_dir,
            config_path=args.config,
            model_types=model_types,
            seeds=args.seeds,
            device_str=args.device,
            run_id=args.run_id,
            overrides=overrides,
        )
        print(
            {
                "selected_model_family": summary["selected_model_family"],
                "best_checkpoint_dir": summary["best_checkpoint_dir"],
                "models": summary["models"],
            }
        )
        return 0
    except Exception as exc:
        splits_state_city = "unknown"
        try:
            splits_state_city = load_preprocessed_splits(
                args.preprocessed_dir
            ).state.city_config_hash
        except Exception:
            pass
        fail_manifest = RunManifest(
            run_id=args.run_id,
            stage="prediction_train",
            status=RunStatus.FAILED,
            city_config_hash=splits_state_city,
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            git_sha="unknown",
            master_seed=0,
            error_message=str(exc),
        )
        write_run_manifest(args.output_dir, fail_manifest)
        print(build_stage_error_payload("prediction_train", exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
