"""Tests for synthetic data generation, validation, determinism, and stress benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.spatial import ZONE_IDS, load_city_config
from data.generate import (
    compute_dataset_hashes,
    generate_dataset,
    load_synthetic_config,
    run_stress_benchmark,
    save_dataset_bundle,
)
from data.validate import validate_dataset_bundle, validate_dataset_dir


def test_deterministic_generation_and_validation(tmp_path: Path) -> None:
    cfg = load_synthetic_config("configs/synthetic_data.yaml")
    city = load_city_config("configs/city.yaml")

    b1 = generate_dataset(cfg, city=city, seed=20260501, mode="smoke")
    b2 = generate_dataset(cfg, city=city, seed=20260501, mode="smoke")
    b3 = generate_dataset(cfg, city=city, seed=999999, mode="smoke")

    assert compute_dataset_hashes(b1) == compute_dataset_hashes(b2)
    assert compute_dataset_hashes(b1) != compute_dataset_hashes(b3)

    assert b1.metadata["num_bins"] == 288
    assert b1.metadata["num_zone_time_rows"] == 288 * len(ZONE_IDS)
    assert b1.metadata["zero_call_zone_bins"] > 0

    report = validate_dataset_bundle(
        b1, city=city, expected_num_bins=288, check_determinism_cfg=cfg
    )
    assert report.passed is True
    assert report.errors == []

    # Persistence roundtrip and directory validation
    out_dir = tmp_path / "smoke_ds"
    save_dataset_bundle(b1, out_dir, run_id="test_smoke_ds")
    assert (out_dir / "_SUCCEEDED").exists()
    dir_report = validate_dataset_dir(out_dir, expected_num_bins=288)
    assert dir_report.passed is True


def test_events_announced_vs_unannounced_and_weather_forecasts() -> None:
    cfg = load_synthetic_config("configs/synthetic_data.yaml")
    bundle = generate_dataset(cfg, seed=42, hours=72)
    ev = bundle.events_df
    assert len(ev) > 0
    assert {"announced", "unannounced"}.issubset(set(ev["announcement_type"].unique()))

    announced = ev.loc[ev["announcement_type"] == "announced"].iloc[0]
    unannounced = ev.loc[ev["announcement_type"] == "unannounced"].iloc[0]
    assert announced["available_at"] < announced["event_start"]
    assert unannounced["available_at"] == unannounced["event_start"]

    w = bundle.weather_df
    assert {"observed", "forecast"}.issubset(set(w["record_type"].unique()))


def test_stress_benchmark_metrics(tmp_path: Path) -> None:
    cfg = load_synthetic_config("configs/synthetic_data.yaml")
    report = run_stress_benchmark(
        cfg,
        tmp_path / "stress",
        num_calls=15_000,
        seed=42,
        run_id="test_stress_15k",
    )
    assert report["num_calls_processed"] == 15_000
    assert report["aggregated_calls_checksum"] == 15_000
    assert report["elapsed_s"] > 0.0
    assert report["peak_rss_mb"] > 0.0
    assert report["throughput_calls_per_s"] > 0.0
    assert (tmp_path / "stress" / "_SUCCEEDED").exists()


def test_sample_directory_exists_and_validates() -> None:
    sample_dir = Path("data/samples")
    if not sample_dir.exists():
        pytest.skip("data/samples not present")
    report = validate_dataset_dir(sample_dir, expected_num_bins=48)
    assert report.passed is True
