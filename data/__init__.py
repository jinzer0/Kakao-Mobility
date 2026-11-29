"""Synthetic call, weather, event, and traffic data generation and validation (W1)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "SyntheticDatasetBundle",
    "ValidationReport",
    "compute_dataset_hashes",
    "generate_dataset",
    "load_synthetic_config",
    "run_stress_benchmark",
    "validate_dataset_bundle",
    "validate_dataset_dir",
]


def __getattr__(name: str) -> Any:
    if name in {
        "SyntheticDatasetBundle",
        "compute_dataset_hashes",
        "generate_dataset",
        "load_synthetic_config",
        "run_stress_benchmark",
    }:
        from data import generate

        return getattr(generate, name)
    if name in {"ValidationReport", "validate_dataset_bundle", "validate_dataset_dir"}:
        from data import validate

        return getattr(validate, name)
    raise AttributeError(f"module 'data' has no attribute {name!r}")
