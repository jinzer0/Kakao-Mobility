"""Validation checks for synthetic datasets: determinism, coverage, bounds, and schemas."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from common.errors import SchemaValidationError
from common.ids_time import ensure_unique_ids, parse_kst_timestamp
from common.protocols import CallRecord
from common.spatial import (
    ZONE_IDS,
    CityConfig,
    SpatialTransformer,
    compute_city_config_hash,
    load_city_config,
)
from common.storage import read_json, read_parquet, write_json
from data.generate import (
    SyntheticDatasetBundle,
    compute_dataset_hashes,
    generate_dataset,
    load_synthetic_config,
)


@dataclass(frozen=True)
class ValidationReport:
    """Result summary of synthetic dataset validation."""

    passed: bool
    checks: dict[str, bool]
    details: dict[str, Any]
    errors: list[str]


def validate_dataset_bundle(
    bundle: SyntheticDatasetBundle,
    *,
    city: CityConfig | None = None,
    expected_num_bins: int | None = None,
    check_determinism_cfg: dict[str, Any] | None = None,
    sample_record_limit: int | None = 5000,
) -> ValidationReport:
    """Validate synthetic dataset coverage, coordinates, Geohash, schemas, and determinism."""
    city_cfg = city or load_city_config("configs/city.yaml")
    tf = SpatialTransformer(city_cfg)
    errors: list[str] = []
    checks: dict[str, bool] = {}

    calls_df = bundle.calls_df
    weather_df = bundle.weather_df
    events_df = bundle.events_df
    traffic_df = bundle.traffic_df
    bin_obs_df = bundle.bin_observations_df

    # 1. Coverage & 9-zone x 5-min grid completeness
    actual_zone_time_rows = len(bin_obs_df)
    actual_zones = set(bin_obs_df["zone_id"].unique())
    grid_ok = actual_zones == set(ZONE_IDS) and actual_zone_time_rows % len(ZONE_IDS) == 0
    actual_bins = actual_zone_time_rows // len(ZONE_IDS)
    if expected_num_bins is not None and actual_bins != expected_num_bins:
        grid_ok = False
        errors.append(f"Expected {expected_num_bins} bins, found {actual_bins}")
    if not grid_ok and actual_zones != set(ZONE_IDS):
        errors.append(f"Missing zones in bin_observations: {set(ZONE_IDS) - actual_zones}")
    checks["grid_completeness"] = grid_ok

    # 2. Both non-empty calls and zero-call bins present
    has_calls = len(calls_df) > 0
    has_zero_bins = bool(
        ((bin_obs_df["observed_calls"] == 0) & (~bin_obs_df["calls_missing"])).any()
    )
    if not has_calls:
        errors.append("calls_df is empty")
    if not has_zero_bins and actual_bins >= 12:
        errors.append("Expected at least one zero-call bin")
    checks["calls_and_zero_bins_present"] = has_calls and (has_zero_bins or actual_bins < 12)

    # 3. Call uniqueness, chronological ordering, bounds, Geohash, roundtrip tolerance
    coords_ok = True
    try:
        ensure_unique_ids(calls_df["call_id"].tolist(), label="call_id")
    except Exception as exc:
        coords_ok = False
        errors.append(f"call_id uniqueness failed: {exc}")

    if len(calls_df) > 0:
        expected_synth = bool(bundle.metadata.get("is_synthetic", True))
        if not bool((calls_df["is_synthetic"] == expected_synth).all()) or calls_df[
            "is_test_fixture"
        ].any():
            coords_ok = False
            errors.append(
                f"calls must have is_synthetic={expected_synth} and is_test_fixture=False"
            )

        # Monotonic timestamp ordering
        ts_series = pd.to_datetime(calls_df["requested_at"])
        if not ts_series.is_monotonic_increasing:
            coords_ok = False
            errors.append("calls_df requested_at is not monotonically non-decreasing")

        # Vectorized bounds check + sampled CallRecord + roundtrip check
        ox = calls_df["origin_x_m"].to_numpy()
        oz = calls_df["origin_z_m"].to_numpy()
        dx = calls_df["dest_x_m"].to_numpy()
        dz = calls_df["dest_z_m"].to_numpy()
        g = city_cfg.grid
        in_bounds = bool(
            (ox >= g.origin_x_m).all()
            and (ox <= g.max_x_m).all()
            and (oz >= g.origin_z_m).all()
            and (oz <= g.max_z_m).all()
            and (dx >= g.origin_x_m).all()
            and (dx <= g.max_x_m).all()
            and (dz >= g.origin_z_m).all()
            and (dz <= g.max_z_m).all()
        )
        if not in_bounds:
            coords_ok = False
            errors.append("Some call coordinates fall outside 3x3 city bounds")

        tol = city_cfg.coordinate_transform.roundtrip_tolerance_m
        subset = calls_df if sample_record_limit is None else calls_df.iloc[:sample_record_limit]
        for row in subset.to_dict("records"):
            try:
                rec = CallRecord.model_validate(row)
                if tf.unity_to_zone_id(rec.origin_x_m, rec.origin_z_m) != rec.origin_zone_id:
                    raise SchemaValidationError(f"origin_zone_id mismatch for {rec.call_id}")
                if tf.unity_to_zone_id(rec.dest_x_m, rec.dest_z_m) != rec.dest_zone_id:
                    raise SchemaValidationError(f"dest_zone_id mismatch for {rec.call_id}")
                rx, rz = tf.latlon_to_unity(rec.origin_lat, rec.origin_lon)
                if abs(rx - rec.origin_x_m) > tol or abs(rz - rec.origin_z_m) > tol:
                    raise SchemaValidationError(f"Roundtrip tolerance exceeded for {rec.call_id}")
                gh = tf.encode_geohash(rec.origin_lat, rec.origin_lon)
                if gh != rec.origin_geohash:
                    raise SchemaValidationError(f"origin_geohash mismatch for {rec.call_id}")
            except Exception as exc:
                coords_ok = False
                errors.append(str(exc))
                break
    checks["call_records_and_spatial"] = coords_ok

    # 4. External tables: available_at, announced/unannounced, observed/forecast
    ext_ok = True
    for name, df in (("weather", weather_df), ("traffic", traffic_df)):
        if "available_at" not in df.columns or len(df) == 0:
            ext_ok = False
            errors.append(f"{name} missing available_at or empty")
        else:
            parse_kst_timestamp(str(df["available_at"].iloc[0]))
    if "record_type" in weather_df.columns:
        rtypes = set(weather_df["record_type"].unique())
        if "observed" not in rtypes or (actual_bins >= 12 and "forecast" not in rtypes):
            ext_ok = False
            errors.append(f"weather record_types incomplete: {rtypes}")
    if len(events_df) > 0:
        for ts in events_df["available_at"].head(10):
            parse_kst_timestamp(str(ts))
        if actual_bins >= 288:
            ann_types = set(events_df["announcement_type"].unique())
            if not {"announced", "unannounced"}.issubset(ann_types):
                ext_ok = False
                errors.append(f"Expected both announced and unannounced events, got {ann_types}")
    checks["external_series"] = ext_ok

    # 5. Determinism verification (optional regeneration comparison)
    det_ok = True
    if check_determinism_cfg is not None:
        regen = generate_dataset(
            check_determinism_cfg,
            city=city_cfg,
            seed=int(bundle.metadata["seed"]),
            mode=str(bundle.metadata["mode"]),
        )
        h1 = compute_dataset_hashes(bundle)
        h2 = compute_dataset_hashes(regen)
        if h1 != h2:
            det_ok = False
            errors.append(f"Determinism hash mismatch: {h1} != {h2}")
    checks["determinism"] = det_ok

    passed = all(checks.values()) and len(errors) == 0
    details = {
        "actual_bins": actual_bins,
        "actual_zone_time_rows": actual_zone_time_rows,
        "total_calls": int(len(calls_df)),
        "city_config_hash": compute_city_config_hash(city_cfg),
        "table_hashes": compute_dataset_hashes(bundle),
    }
    return ValidationReport(passed=passed, checks=checks, details=details, errors=errors)


def validate_dataset_dir(
    data_dir: Path | str,
    *,
    city_config_path: Path | str = "configs/city.yaml",
    expected_num_bins: int | None = None,
    check_determinism_config: Path | str | None = None,
    sample_record_limit: int | None = 5000,
) -> ValidationReport:
    """Load persisted Parquet dataset directory and run validation checks."""
    d = Path(data_dir)
    city_cfg = load_city_config(city_config_path)
    meta = read_json(d / "metadata.json")
    bundle = SyntheticDatasetBundle(
        calls_df=read_parquet(d / "calls.parquet"),
        weather_df=read_parquet(d / "weather.parquet"),
        events_df=read_parquet(d / "events.parquet"),
        traffic_df=read_parquet(d / "traffic.parquet"),
        bin_observations_df=read_parquet(d / "bin_observations.parquet"),
        metadata=meta,
    )
    det_cfg = load_synthetic_config(check_determinism_config) if check_determinism_config else None
    return validate_dataset_bundle(
        bundle,
        city=city_cfg,
        expected_num_bins=expected_num_bins,
        check_determinism_cfg=det_cfg,
        sample_record_limit=sample_record_limit,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate generated synthetic dataset.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--city-config", default="configs/city.yaml")
    parser.add_argument("--expected-bins", type=int, default=None)
    parser.add_argument("--check-determinism-config", default=None)
    parser.add_argument("--report-path", default=None)
    parser.add_argument("--sample-record-limit", type=int, default=5000)
    args = parser.parse_args(argv)

    report = validate_dataset_dir(
        args.data_dir,
        city_config_path=args.city_config,
        expected_num_bins=args.expected_bins,
        check_determinism_config=args.check_determinism_config,
        sample_record_limit=args.sample_record_limit if args.sample_record_limit > 0 else None,
    )
    payload = {
        "passed": report.passed,
        "checks": report.checks,
        "details": report.details,
        "errors": report.errors,
    }
    if args.report_path:
        write_json(args.report_path, payload)
    print(payload)
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
