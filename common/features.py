"""Frozen input feature contract: [B, 24, F], exact feature order, missingness flags, and hash."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from common.errors import NonFiniteValueError, SchemaValidationError
from common.spatial import ZONE_IDS
from common.storage import sha256_canonical_json

HISTORY_WINDOW_STEPS: int = 24
FORECAST_HORIZON_STEPS: int = 6
NUM_ZONES: int = 9
FEATURE_DTYPE: str = "float32"
SCALER_VERSION: str = "standard_v1_train_only"

PER_ZONE_FEATURE_BASES: tuple[str, ...] = (
    "calls_count",
    "calls_missing",
    "calls_lag_1",
    "calls_lag_3",
    "calls_lag_6",
    "calls_lag_12",
    "calls_lag_288",
    "calls_lag_2016",
    "calls_ma_6",
    "calls_ma_12",
    "neighbor_calls_mean",
    "event_intensity",
)

GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday",
    "temp_c",
    "precip_mm",
    "weather_missing",
    "traffic_congestion_idx",
    "traffic_missing",
    "event_missing",
)


def _build_feature_names() -> tuple[str, ...]:
    names: list[str] = []
    for zid in ZONE_IDS:
        tag = zid.replace("(", "z").replace(",", "_").replace(")", "")
        for base in PER_ZONE_FEATURE_BASES:
            names.append(f"{tag}__{base}")
    names.extend(GLOBAL_FEATURE_NAMES)
    return tuple(names)


FEATURE_NAMES: tuple[str, ...] = _build_feature_names()
NUM_FEATURES: int = len(FEATURE_NAMES)  # 9 * 12 + 12 = 120

MISSINGNESS_FLAG_FEATURES: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES if name.endswith("_missing")
)


@dataclass(frozen=True)
class FeatureSchemaSpec:
    """Immutable specification of the [B, 24, F] model input tensor."""

    schema_version: str = "1.0.0"
    history_window_steps: int = HISTORY_WINDOW_STEPS
    forecast_horizon_steps: int = FORECAST_HORIZON_STEPS
    zone_order: tuple[str, ...] = ZONE_IDS
    per_zone_features: tuple[str, ...] = PER_ZONE_FEATURE_BASES
    global_features: tuple[str, ...] = GLOBAL_FEATURE_NAMES
    feature_names: tuple[str, ...] = FEATURE_NAMES
    missingness_flags: tuple[str, ...] = MISSINGNESS_FLAG_FEATURES
    dtype: str = FEATURE_DTYPE
    scaler_version: str = SCALER_VERSION

    @property
    def num_features(self) -> int:
        return len(self.feature_names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "history_window_steps": self.history_window_steps,
            "forecast_horizon_steps": self.forecast_horizon_steps,
            "zone_order": list(self.zone_order),
            "per_zone_features": list(self.per_zone_features),
            "global_features": list(self.global_features),
            "feature_names": list(self.feature_names),
            "missingness_flags": list(self.missingness_flags),
            "dtype": self.dtype,
            "scaler_version": self.scaler_version,
        }


FEATURE_SCHEMA = FeatureSchemaSpec()


def compute_feature_schema_hash(schema: FeatureSchemaSpec = FEATURE_SCHEMA) -> str:
    """Compute canonical SHA-256 hash of the frozen feature schema."""
    return sha256_canonical_json(schema.to_dict())


FEATURE_SCHEMA_HASH: str = compute_feature_schema_hash(FEATURE_SCHEMA)


def validate_feature_tensor(
    array: NDArray[np.floating[Any]],
    *,
    schema: FeatureSchemaSpec = FEATURE_SCHEMA,
    expected_batch_size: int | None = None,
) -> NDArray[np.float32]:
    """Validate [B, 24, F] shape, finiteness, and float32 dtype."""
    if not isinstance(array, np.ndarray):
        raise SchemaValidationError(f"Expected numpy.ndarray, got {type(array).__name__}")
    if array.ndim != 3:
        raise SchemaValidationError(f"Expected 3D tensor [B, 24, F], got shape {array.shape}")
    batch, steps, feats = array.shape
    if batch <= 0:
        raise SchemaValidationError(f"Batch size must be >= 1, got {batch}")
    if expected_batch_size is not None and batch != expected_batch_size:
        raise SchemaValidationError(
            f"Expected batch size {expected_batch_size}, got {batch}"
        )
    if steps != schema.history_window_steps:
        raise SchemaValidationError(
            f"Expected history window {schema.history_window_steps}, got {steps}"
        )
    if feats != schema.num_features:
        raise SchemaValidationError(
            f"Expected {schema.num_features} features, got {feats}"
        )
    if not np.all(np.isfinite(array)):
        raise NonFiniteValueError("Feature tensor contains NaN or Infinity values")
    if str(array.dtype) != schema.dtype:
        raise SchemaValidationError(f"Expected dtype {schema.dtype}, got {array.dtype}")
    return array.astype(np.float32, copy=False)
