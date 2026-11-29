"""Spatiotemporal preprocessing, causal external joins, feature engineering, and splitting (W1)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "PreprocessedDataset",
    "PreprocessingState",
    "SplitBoundaries",
    "aggregate_calls_to_grid",
    "build_complete_time_axis",
    "build_feature_matrix",
    "build_inference_tensor",
    "build_windowed_splits",
    "compute_chronological_splits",
    "join_external_as_of",
    "map_calls_to_zones",
    "run_preprocessing_pipeline",
]


def __getattr__(name: str) -> Any:
    if name in {"map_calls_to_zones"}:
        from module2_preprocessing import spatial

        return getattr(spatial, name)
    if name in {"aggregate_calls_to_grid", "build_complete_time_axis"}:
        from module2_preprocessing import temporal

        return getattr(temporal, name)
    if name in {"join_external_as_of"}:
        from module2_preprocessing import external

        return getattr(external, name)
    if name in {"build_feature_matrix"}:
        from module2_preprocessing import features

        return getattr(features, name)
    if name in {"SplitBoundaries", "build_windowed_splits", "compute_chronological_splits"}:
        from module2_preprocessing import splits

        return getattr(splits, name)
    if name in {
        "PreprocessedDataset",
        "PreprocessingState",
        "build_inference_tensor",
        "run_preprocessing_pipeline",
    }:
        from module2_preprocessing import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module 'module2_preprocessing' has no attribute {name!r}")
