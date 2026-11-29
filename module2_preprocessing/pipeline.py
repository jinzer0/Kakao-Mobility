"""End-to-end preprocessing pipeline, train-only scaler state, and live inference windowing."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from common.errors import RunStatus, SchemaValidationError
from common.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_HASH,
    HISTORY_WINDOW_STEPS,
    MISSINGNESS_FLAG_FEATURES,
    NUM_FEATURES,
    SCALER_VERSION,
    validate_feature_tensor,
)
from common.ids_time import floor_to_bucket, parse_kst_timestamp, validate_run_id
from common.spatial import SpatialTransformer, compute_city_config_hash, load_city_config
from common.storage import (
    read_json,
    read_parquet,
    read_yaml,
    sha256_file,
    write_json,
)
from module2_preprocessing.external import join_external_as_of
from module2_preprocessing.features import build_feature_matrix
from module2_preprocessing.splits import (
    SplitBoundaries,
    build_windowed_splits,
    compute_chronological_splits,
)
from module2_preprocessing.temporal import aggregate_calls_to_grid
from scripts.pipeline_contract import RunManifest, build_stage_error_payload, write_run_manifest

_UNSCALED_FEATURE_SET = set(MISSINGNESS_FLAG_FEATURES) | {"is_weekend", "is_holiday"}


@dataclass(frozen=True)
class PreprocessingState:
    """Train-only fitted scaler and imputation statistics (serializable JSON)."""

    schema_version: str
    scaler_version: str
    feature_schema_hash: str
    city_config_hash: str
    step_s: int
    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    scaled_mask: tuple[bool, ...]
    train_medians: dict[str, float]
    holidays: tuple[str, ...]
    timezone: str = "Asia/Seoul"

    def transform_2d(self, features_2d: np.ndarray) -> np.ndarray:
        """Apply frozen train-only standardization to [T, 120] float32 array."""
        if features_2d.ndim != 2 or features_2d.shape[1] != NUM_FEATURES:
            raise SchemaValidationError(
                f"Expected [T, {NUM_FEATURES}] array, got {features_2d.shape}"
            )
        mean_arr = np.asarray(self.mean, dtype=np.float32)
        std_arr = np.asarray(self.std, dtype=np.float32)
        mask_arr = np.asarray(self.scaled_mask, dtype=bool)
        out = features_2d.astype(np.float32, copy=True)
        out[:, mask_arr] = (out[:, mask_arr] - mean_arr[mask_arr]) / std_arr[mask_arr]
        return out

    def transform_3d(self, tensor_3d: np.ndarray) -> np.ndarray:
        """Apply frozen train-only standardization to [B, 24, 120] tensor and validate."""
        if tensor_3d.ndim != 3 or tensor_3d.shape[2] != NUM_FEATURES:
            raise SchemaValidationError(
                f"Expected [B, 24, {NUM_FEATURES}] tensor, got {tensor_3d.shape}"
            )
        mean_arr = np.asarray(self.mean, dtype=np.float32)
        std_arr = np.asarray(self.std, dtype=np.float32)
        mask_arr = np.asarray(self.scaled_mask, dtype=bool)
        out = tensor_3d.astype(np.float32, copy=True)
        out[:, :, mask_arr] = (out[:, :, mask_arr] - mean_arr[mask_arr]) / std_arr[mask_arr]
        return validate_feature_tensor(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "scaler_version": self.scaler_version,
            "feature_schema_hash": self.feature_schema_hash,
            "city_config_hash": self.city_config_hash,
            "step_s": self.step_s,
            "feature_names": list(self.feature_names),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "scaled_mask": [bool(v) for v in self.scaled_mask],
            "train_medians": {k: float(v) for k, v in self.train_medians.items()},
            "holidays": list(self.holidays),
            "timezone": self.timezone,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PreprocessingState:
        if payload.get("feature_schema_hash") != FEATURE_SCHEMA_HASH:
            got_hash = payload.get("feature_schema_hash")
            raise SchemaValidationError(
                f"feature_schema_hash mismatch: {got_hash} != {FEATURE_SCHEMA_HASH}"
            )
        return cls(
            schema_version=str(payload["schema_version"]),
            scaler_version=str(payload["scaler_version"]),
            feature_schema_hash=str(payload["feature_schema_hash"]),
            city_config_hash=str(payload["city_config_hash"]),
            step_s=int(payload["step_s"]),
            feature_names=tuple(str(x) for x in payload["feature_names"]),
            mean=tuple(float(x) for x in payload["mean"]),
            std=tuple(float(x) for x in payload["std"]),
            scaled_mask=tuple(bool(x) for x in payload["scaled_mask"]),
            train_medians={str(k): float(v) for k, v in payload["train_medians"].items()},
            holidays=tuple(str(x) for x in payload.get("holidays", [])),
            timezone=str(payload.get("timezone", "Asia/Seoul")),
        )


@dataclass(frozen=True)
class PreprocessedDataset:
    """Complete preprocessed output ready for Module 3 training and evaluation."""

    X_train: np.ndarray
    y_train: np.ndarray
    issued_at_train: list[str]
    X_val: np.ndarray
    y_val: np.ndarray
    issued_at_val: list[str]
    X_test: np.ndarray
    y_test: np.ndarray
    issued_at_test: list[str]
    state: PreprocessingState
    splits: SplitBoundaries
    excluded_boundary_anchors: list[int]
    raw_features_2d: np.ndarray
    targets_2d: np.ndarray
    axis_df: pd.DataFrame


def fit_preprocessing_state(
    raw_features_train: np.ndarray,
    *,
    calls_counts_train: np.ndarray,
    temp_train: np.ndarray,
    precip_train: np.ndarray,
    traffic_train: np.ndarray,
    city_config_hash: str,
    step_s: int = 300,
    holidays: tuple[str, ...] = (),
    timezone: str = "Asia/Seoul",
) -> PreprocessingState:
    """Fit imputation medians and standard scaler strictly on the TRAIN split only."""
    if raw_features_train.ndim != 2 or raw_features_train.shape[1] != NUM_FEATURES:
        raise SchemaValidationError(
            f"Expected [N_train, {NUM_FEATURES}], got {raw_features_train.shape}"
        )

    def _safe_median(arr: np.ndarray, default: float) -> float:
        finite = arr[np.isfinite(arr)]
        return float(np.median(finite)) if finite.size > 0 else default

    medians: dict[str, float] = {
        "temp_c": _safe_median(temp_train, 10.0),
        "precip_mm": _safe_median(precip_train, 0.0),
        "traffic_congestion_idx": _safe_median(traffic_train, 0.3),
    }
    for z in range(calls_counts_train.shape[1]):
        medians[f"calls_zone_{z}"] = _safe_median(calls_counts_train[:, z], 0.0)

    scaled_mask = tuple(name not in _UNSCALED_FEATURE_SET for name in FEATURE_NAMES)
    means = np.mean(raw_features_train.astype(np.float64), axis=0)
    stds = np.std(raw_features_train.astype(np.float64), axis=0)

    mean_list: list[float] = []
    std_list: list[float] = []
    for idx, is_scaled in enumerate(scaled_mask):
        if is_scaled:
            mean_list.append(float(means[idx]))
            s_val = float(stds[idx])
            std_list.append(s_val if s_val > 1e-6 else 1.0)
        else:
            mean_list.append(0.0)
            std_list.append(1.0)

    return PreprocessingState(
        schema_version="1.0.0",
        scaler_version=SCALER_VERSION,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        city_config_hash=city_config_hash,
        step_s=step_s,
        feature_names=FEATURE_NAMES,
        mean=tuple(mean_list),
        std=tuple(std_list),
        scaled_mask=scaled_mask,
        train_medians=medians,
        holidays=holidays,
        timezone=timezone,
    )


def preprocess_tables(
    calls_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    events_df: pd.DataFrame,
    traffic_df: pd.DataFrame,
    *,
    bin_observations_df: pd.DataFrame | None,
    start_time: str,
    end_time: str,
    features_cfg: dict[str, Any],
    city_cfg_path: Path | str | None = None,
) -> PreprocessedDataset:
    """Run causal gridding, external joins, train-only fitting, and 12w/3w/3w splitting."""
    city_path = city_cfg_path or features_cfg.get("city_config_path", "configs/city.yaml")
    city = load_city_config(city_path)
    city_hash = compute_city_config_hash(city)
    tf = SpatialTransformer(city)
    step_s = int(features_cfg.get("step_s", 300))
    holidays = tuple(str(h) for h in features_cfg.get("holidays", []))
    tz_name = str(features_cfg.get("timezone", "Asia/Seoul"))
    feature_tz = ZoneInfo(tz_name)

    axis_df, counts_raw, calls_missing = aggregate_calls_to_grid(
        calls_df,
        start_time=start_time,
        end_time=end_time,
        step_s=step_s,
        bin_observations_df=bin_observations_df,
        tf=tf,
    )
    num_bins = len(axis_df)
    split_cfg = features_cfg.get("splits", {})
    splits = compute_chronological_splits(
        num_bins,
        step_s=step_s,
        train_weeks=int(split_cfg.get("train_weeks", 12)),
        val_weeks=int(split_cfg.get("val_weeks", 3)),
        test_weeks=int(split_cfg.get("test_weeks", 3)),
    )

    external = join_external_as_of(
        axis_df,
        weather_df=weather_df,
        events_df=events_df,
        traffic_df=traffic_df,
    )

    # First pass raw build using train-only medians (computed strictly on [:splits.train_end])
    prelim_state = fit_preprocessing_state(
        np.zeros((max(1, splits.train_end), NUM_FEATURES), dtype=np.float32),
        calls_counts_train=counts_raw[: splits.train_end],
        temp_train=external.temp_c[: splits.train_end],
        precip_train=external.precip_mm[: splits.train_end],
        traffic_train=external.traffic_congestion_idx[: splits.train_end],
        city_config_hash=city_hash,
        step_s=step_s,
        holidays=holidays,
        timezone=tz_name,
    )

    raw_features_2d, targets_2d = build_feature_matrix(
        axis_df,
        counts_raw,
        calls_missing,
        external,
        tf=tf,
        holidays=set(holidays),
        fallback_medians=prelim_state.train_medians,
        feature_tz=feature_tz,
    )

    # Fit standard scaler strictly on train split rows only!
    state = fit_preprocessing_state(
        raw_features_2d[: splits.train_end],
        calls_counts_train=counts_raw[: splits.train_end],
        temp_train=external.temp_c[: splits.train_end],
        precip_train=external.precip_mm[: splits.train_end],
        traffic_train=external.traffic_congestion_idx[: splits.train_end],
        city_config_hash=city_hash,
        step_s=step_s,
        holidays=holidays,
        timezone=tz_name,
    )
    scaled_2d = state.transform_2d(raw_features_2d)

    windowed = build_windowed_splits(
        scaled_2d,
        targets_2d,
        axis_df,
        splits,
        history_steps=int(features_cfg.get("history_window_steps", HISTORY_WINDOW_STEPS)),
        horizon_steps=int(features_cfg.get("forecast_horizon_steps", 6)),
    )

    return PreprocessedDataset(
        X_train=windowed.X_train,
        y_train=windowed.y_train,
        issued_at_train=windowed.issued_at_train,
        X_val=windowed.X_val,
        y_val=windowed.y_val,
        issued_at_val=windowed.issued_at_val,
        X_test=windowed.X_test,
        y_test=windowed.y_test,
        issued_at_test=windowed.issued_at_test,
        state=state,
        splits=splits,
        excluded_boundary_anchors=windowed.excluded_boundary_anchors,
        raw_features_2d=raw_features_2d,
        targets_2d=targets_2d,
        axis_df=axis_df,
    )


def build_inference_tensor(
    as_of: datetime | str,
    calls_df: pd.DataFrame,
    *,
    weather_df: pd.DataFrame | None = None,
    events_df: pd.DataFrame | None = None,
    traffic_df: pd.DataFrame | None = None,
    bin_observations_df: pd.DataFrame | None = None,
    state: PreprocessingState,
    city_config_path: Path | str = "configs/city.yaml",
    strict_raise_on_future: bool = False,
    lookback_bins_for_lags: int = 2040,
) -> np.ndarray:
    """Build a single [1, 24, 120] float32 feature tensor strictly using info <= as_of."""
    as_of_dt = parse_kst_timestamp(as_of)
    bucket = floor_to_bucket(as_of_dt, step_s=state.step_s)
    # Whether aligned to a 5-min boundary or mid-bin, completed bins end at bucket.start.
    window_end_dt = bucket.start
    total_bins = max(HISTORY_WINDOW_STEPS, lookback_bins_for_lags)
    window_start_dt = window_end_dt - timedelta(seconds=total_bins * state.step_s)

    city = load_city_config(city_config_path)
    tf = SpatialTransformer(city)
    axis_df, counts_raw, calls_missing = aggregate_calls_to_grid(
        calls_df,
        start_time=window_start_dt,
        end_time=window_end_dt,
        step_s=state.step_s,
        bin_observations_df=bin_observations_df,
        tf=tf,
        as_of=as_of_dt,
    )
    external = join_external_as_of(
        axis_df,
        weather_df=weather_df,
        events_df=events_df,
        traffic_df=traffic_df,
        as_of=as_of_dt,
        strict_raise_on_future=strict_raise_on_future,
    )
    raw_2d, _ = build_feature_matrix(
        axis_df,
        counts_raw,
        calls_missing,
        external,
        tf=tf,
        holidays=set(state.holidays),
        fallback_medians=state.train_medians,
        feature_tz=ZoneInfo(state.timezone),
    )
    scaled_2d = state.transform_2d(raw_2d)
    window = scaled_2d[-HISTORY_WINDOW_STEPS:, :][None, :, :]
    return validate_feature_tensor(window, expected_batch_size=1)


def run_preprocessing_pipeline(
    data_dir: Path | str,
    output_dir: Path | str,
    *,
    features_config_path: Path | str = "configs/features.yaml",
    run_id: str = "w1_preprocess_01",
) -> dict[str, Path]:
    """Load synthetic Parquet dir, build causal splits & scaler, save artifacts + manifest."""
    validate_run_id(run_id)
    d_dir = Path(data_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    features_cfg = read_yaml(features_config_path)
    meta = read_json(d_dir / "metadata.json")
    calls_df = read_parquet(d_dir / "calls.parquet")
    weather_df = read_parquet(d_dir / "weather.parquet")
    events_df = read_parquet(d_dir / "events.parquet")
    traffic_df = read_parquet(d_dir / "traffic.parquet")
    bin_obs_path = d_dir / "bin_observations.parquet"
    bin_obs_df = read_parquet(bin_obs_path) if bin_obs_path.exists() else None

    result = preprocess_tables(
        calls_df,
        weather_df,
        events_df,
        traffic_df,
        bin_observations_df=bin_obs_df,
        start_time=str(meta["start_time"]),
        end_time=str(meta["end_time"]),
        features_cfg=features_cfg,
    )

    state_path = write_json(out / "preprocessing_state.json", result.state.to_dict())
    splits_path = out / "dataset_splits.npz"
    np.savez_compressed(
        splits_path,
        X_train=result.X_train,
        y_train=result.y_train,
        issued_at_train=np.asarray(result.issued_at_train, dtype=str),
        X_val=result.X_val,
        y_val=result.y_val,
        issued_at_val=np.asarray(result.issued_at_val, dtype=str),
        X_test=result.X_test,
        y_test=result.y_test,
        issued_at_test=np.asarray(result.issued_at_test, dtype=str),
        raw_features_2d=result.raw_features_2d,
        targets_2d=result.targets_2d,
        bin_starts=np.asarray(result.axis_df["bin_start"].astype(str).tolist(), dtype=str),
    )
    split_summary = {
        "train_bins": [result.splits.train_start, result.splits.train_end],
        "val_bins": [result.splits.val_start, result.splits.val_end],
        "test_bins": [result.splits.test_start, result.splits.test_end],
        "n_train_samples": int(len(result.X_train)),
        "n_val_samples": int(len(result.X_val)),
        "n_test_samples": int(len(result.X_test)),
        "excluded_boundary_anchors": result.excluded_boundary_anchors,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "scaler_version": result.state.scaler_version,
        "city_config_hash": result.state.city_config_hash,
    }
    summary_path = write_json(out / "split_summary.json", split_summary)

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
        stage="preprocessing",
        status=RunStatus.SUCCEEDED,
        city_config_hash=result.state.city_config_hash,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha=git_sha,
        master_seed=int(meta.get("seed", 0)),
        data_version=str(
            meta.get("source") or f"synth_{meta.get('mode', 'unknown')}_seed{meta.get('seed', 0)}"
        ),
        artifacts={
            "preprocessing_state": str(state_path),
            "dataset_splits": str(splits_path),
            "split_summary": str(summary_path),
        },
        artifact_hashes={
            "preprocessing_state": sha256_file(state_path),
            "dataset_splits": sha256_file(splits_path),
            "split_summary": sha256_file(summary_path),
        },
    )
    manifest_path = write_run_manifest(out, manifest)
    return {
        "preprocessing_state": state_path,
        "dataset_splits": splits_path,
        "split_summary": summary_path,
        "run_manifest": manifest_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Module 2 preprocessing pipeline.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--features-config", default="configs/features.yaml")
    parser.add_argument("--run-id", default="w1_preprocess_01")
    args = parser.parse_args(argv)

    try:
        paths = run_preprocessing_pipeline(
            args.data_dir,
            args.output_dir,
            features_config_path=args.features_config,
            run_id=args.run_id,
        )
        print({k: str(v) for k, v in paths.items()})
        return 0
    except Exception as exc:
        city = load_city_config("configs/city.yaml")
        fail_manifest = RunManifest(
            run_id=args.run_id,
            stage="preprocessing",
            status=RunStatus.FAILED,
            city_config_hash=compute_city_config_hash(city),
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            git_sha="unknown",
            master_seed=0,
            error_message=str(exc),
        )
        write_run_manifest(args.output_dir, fail_manifest)
        print(build_stage_error_payload("preprocessing", exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
