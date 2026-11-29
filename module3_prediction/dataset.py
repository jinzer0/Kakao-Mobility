"""PyTorch datasets and split loaders for [B, 24, 120] -> [B, 6, 9] demand forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common.features import (
    FEATURE_NAMES,
    FORECAST_HORIZON_STEPS,
    HISTORY_WINDOW_STEPS,
    NUM_FEATURES,
    NUM_ZONES,
    PER_ZONE_FEATURE_BASES,
    validate_feature_tensor,
)
from common.storage import read_json
from module2_preprocessing.pipeline import PreprocessingState


@dataclass(frozen=True)
class LoadedSplits:
    """In-memory preprocessed splits and state loaded from Module 2 outputs."""

    X_train: np.ndarray
    y_train: np.ndarray
    issued_at_train: list[str]
    X_val: np.ndarray
    y_val: np.ndarray
    issued_at_val: list[str]
    X_test: np.ndarray
    y_test: np.ndarray
    issued_at_test: list[str]
    raw_features_2d: np.ndarray
    targets_2d: np.ndarray
    bin_starts: list[str]
    state: PreprocessingState
    split_summary: dict[str, Any]


class DemandSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Dataset yielding ([24, 120] float32, [6, 9] float32) pairs."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        if len(features) > 0:
            validate_feature_tensor(features)
        if features.shape[0] != targets.shape[0]:
            raise ValueError(f"Sample count mismatch: {features.shape[0]} vs {targets.shape[0]}")
        if targets.ndim != 3 or targets.shape[1:] != (FORECAST_HORIZON_STEPS, NUM_ZONES):
            raise ValueError(
                f"Targets must have shape [B, {FORECAST_HORIZON_STEPS}, {NUM_ZONES}], "
                f"got {targets.shape}"
            )
        self.x = torch.from_numpy(features.astype(np.float32, copy=False))
        self.y = torch.from_numpy(targets.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def load_preprocessed_splits(preprocessed_dir: Path | str) -> LoadedSplits:
    """Load dataset_splits.npz, preprocessing_state.json, and split_summary.json."""
    pdir = Path(preprocessed_dir)
    state = PreprocessingState.from_dict(read_json(pdir / "preprocessing_state.json"))
    split_summary = read_json(pdir / "split_summary.json")
    with np.load(pdir / "dataset_splits.npz", allow_pickle=False) as npz:
        return LoadedSplits(
            X_train=npz["X_train"].astype(np.float32),
            y_train=npz["y_train"].astype(np.float32),
            issued_at_train=[str(x) for x in npz["issued_at_train"].tolist()],
            X_val=npz["X_val"].astype(np.float32),
            y_val=npz["y_val"].astype(np.float32),
            issued_at_val=[str(x) for x in npz["issued_at_val"].tolist()],
            X_test=npz["X_test"].astype(np.float32),
            y_test=npz["y_test"].astype(np.float32),
            issued_at_test=[str(x) for x in npz["issued_at_test"].tolist()],
            raw_features_2d=npz["raw_features_2d"].astype(np.float32),
            targets_2d=npz["targets_2d"].astype(np.float32),
            bin_starts=(
                [str(x) for x in npz["bin_starts"].tolist()] if "bin_starts" in npz.files else []
            ),
            state=state,
            split_summary=split_summary,
        )


def make_dataloaders(
    splits: LoadedSplits,
    *,
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
    DataLoader[tuple[torch.Tensor, torch.Tensor]],
]:
    """Create deterministic train/val/test PyTorch DataLoaders."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_ds = DemandSequenceDataset(splits.X_train, splits.y_train)
    val_ds = DemandSequenceDataset(splits.X_val, splits.y_val)
    test_ds = DemandSequenceDataset(splits.X_test, splits.y_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=gen,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def extract_unscaled_zone_feature(
    x_scaled: np.ndarray,
    state: PreprocessingState,
    *,
    feature_base: str = "calls_count",
    step_idx: int = -1,
) -> np.ndarray:
    """Invert scaling for one per-zone feature across all 9 zones at history step `step_idx`."""
    if x_scaled.ndim != 3 or x_scaled.shape[1:] != (HISTORY_WINDOW_STEPS, NUM_FEATURES):
        raise ValueError(
            f"Expected [B, {HISTORY_WINDOW_STEPS}, {NUM_FEATURES}], got {x_scaled.shape}"
        )
    base_offset = PER_ZONE_FEATURE_BASES.index(feature_base)
    stride = len(PER_ZONE_FEATURE_BASES)
    col_indices = [z * stride + base_offset for z in range(NUM_ZONES)]
    vals = x_scaled[:, step_idx, col_indices].astype(np.float64, copy=True)
    for z, col in enumerate(col_indices):
        if state.scaled_mask[col]:
            vals[:, z] = vals[:, z] * state.std[col] + state.mean[col]
    return np.maximum(vals, 0.0)


def extract_event_active_mask(
    x_scaled: np.ndarray,
    state: PreprocessingState,
) -> np.ndarray:
    """Return boolean [B] indicating active event at latest history bin."""
    stride = len(PER_ZONE_FEATURE_BASES)
    ev_offset = PER_ZONE_FEATURE_BASES.index("event_intensity")
    col_indices = [z * stride + ev_offset for z in range(NUM_ZONES)]
    assert FEATURE_NAMES[col_indices[0]].endswith("__event_intensity")
    vals = x_scaled[:, -1, col_indices].astype(np.float64, copy=True)
    for z, col in enumerate(col_indices):
        if state.scaled_mask[col]:
            vals[:, z] = vals[:, z] * state.std[col] + state.mean[col]
    return np.any(vals > 1e-3, axis=1)
