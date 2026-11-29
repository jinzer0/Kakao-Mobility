"""CPU checkpoint loading and ForecastProvider implementation (V05, V06)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common.errors import SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH, validate_feature_tensor
from common.ids_time import format_kst_timestamp, parse_kst_timestamp
from common.protocols import ForecastBatch, assert_no_future_leakage
from common.spatial import ZONE_IDS
from common.storage import read_json, write_json, write_parquet
from module2_preprocessing.pipeline import PreprocessingState
from module3_prediction.models import build_model


class CheckpointForecastProvider:
    """Implements common.protocols.ForecastProvider backed by a PyTorch checkpoint on CPU/device."""

    def __init__(
        self,
        model: torch.nn.Module,
        state: PreprocessingState,
        *,
        model_version: str,
        data_version: str,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.state = state
        self.model_version = model_version
        self.data_version = data_version

    @classmethod
    def from_checkpoint_dir(
        cls,
        checkpoint_dir: Path | str,
        *,
        device: str = "cpu",
    ) -> CheckpointForecastProvider:
        """Load trained model checkpoint + PreprocessingState (CPU-compatible by default)."""
        cdir = Path(checkpoint_dir)
        ckpt = torch.load(cdir / "checkpoint.pt", map_location="cpu", weights_only=True)
        state_path = cdir / "preprocessing_state.json"
        if not state_path.exists():
            raise FileNotFoundError(f"Missing preprocessing_state.json in {cdir}")
        state = PreprocessingState.from_dict(read_json(state_path))

        model_cfg = ckpt["model_config"]
        model = build_model(
            model_cfg["model_type"],
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_layers=int(model_cfg["num_layers"]),
            dropout=float(model_cfg["dropout"]),
            output_activation=model_cfg["output_activation"],
            effective_history_steps=int(model_cfg.get("effective_history_steps", 24)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(
            model=model,
            state=state,
            model_version=str(ckpt["model_version"]),
            data_version=str(ckpt["data_version"]),
            device=device,
        )

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Mapping[str, Any] | None = None,
    ) -> ForecastBatch:
        """Return [B, 6, 9] non-negative finite ForecastBatch strictly using info <= as_of."""
        as_of_kst = parse_kst_timestamp(as_of)
        if known_external is not None:
            if "available_timestamps" in known_external:
                assert_no_future_leakage(
                    as_of_kst,
                    known_external["available_timestamps"],
                    label="known_external.available_timestamps",
                )
            for key in ("weather", "events", "traffic"):
                item = known_external.get(key)
                if item is not None and hasattr(item, "__getitem__") and "available_at" in item:
                    assert_no_future_leakage(
                        as_of_kst,
                        list(item["available_at"]),
                        label=f"known_external.{key}",
                    )

        validated = validate_feature_tensor(history)
        x_tensor = torch.from_numpy(validated).to(self.device)
        with torch.no_grad():
            preds = self.model(x_tensor).detach().cpu().numpy().astype(np.float64)

        if not np.all(np.isfinite(preds)):
            raise SchemaValidationError("Model produced non-finite forecast predictions")
        preds = np.maximum(preds, 0.0)

        issued_ts = format_kst_timestamp(as_of_kst)
        issued_list = [issued_ts] * int(validated.shape[0])
        return ForecastBatch(
            issued_at=issued_list,
            predictions=preds.tolist(),
            step_s=self.state.step_s,
            zone_order=list(ZONE_IDS),
            model_version=self.model_version,
            data_version=self.data_version,
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            is_test_fixture=False,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run CPU checkpoint inference on preprocessed split."
    )
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--preprocessed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-limit", type=int, default=64)
    args = parser.parse_args(argv)

    from module3_prediction.dataset import load_preprocessed_splits

    provider = CheckpointForecastProvider.from_checkpoint_dir(
        args.checkpoint_dir, device=args.device
    )
    splits = load_preprocessed_splits(args.preprocessed_dir)
    x_arr = splits.X_val if args.split == "val" else splits.X_test
    issued_arr = splits.issued_at_val if args.split == "val" else splits.issued_at_test
    if args.batch_limit > 0:
        x_arr = x_arr[: args.batch_limit]
        issued_arr = issued_arr[: args.batch_limit]

    # Run batch inference via ForecastProvider per sample or full batch
    as_of_dt = parse_kst_timestamp(issued_arr[-1])
    batch = provider.predict(as_of_dt, x_arr)
    # Restore exact issued_at timestamps for multi-sample split serialization
    exact_batch = ForecastBatch(
        issued_at=list(issued_arr),
        predictions=batch.predictions,
        step_s=batch.step_s,
        zone_order=batch.zone_order,
        model_version=batch.model_version,
        data_version=batch.data_version,
        feature_schema_hash=batch.feature_schema_hash,
        is_test_fixture=False,
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_parquet(out / "predictions.parquet", exact_batch.to_long_frame())
    write_json(
        out / "inference_summary.json",
        {
            "model_version": exact_batch.model_version,
            "data_version": exact_batch.data_version,
            "feature_schema_hash": exact_batch.feature_schema_hash,
            "num_samples": len(exact_batch.issued_at),
            "shape": list(exact_batch.to_numpy().shape),
            "device": args.device,
        },
    )
    print(f"CPU inference OK: shape={exact_batch.to_numpy().shape} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
