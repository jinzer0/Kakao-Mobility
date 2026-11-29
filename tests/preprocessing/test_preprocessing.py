"""Tests for Module 2 preprocessing: spatial, 12w/3w/3w splits, and future-leakage (V03-V05)."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from common.errors import FutureLeakageError, OutOfCityError
from common.features import FEATURE_SCHEMA_HASH, NUM_FEATURES, validate_feature_tensor
from common.ids_time import format_kst_timestamp, parse_kst_timestamp
from common.spatial import SpatialTransformer, load_city_config
from common.storage import read_yaml
from data.generate import generate_dataset, load_synthetic_config
from module2_preprocessing.external import join_external_as_of
from module2_preprocessing.pipeline import build_inference_tensor, preprocess_tables
from module2_preprocessing.spatial import map_calls_to_zones
from module2_preprocessing.splits import compute_chronological_splits
from module2_preprocessing.temporal import aggregate_calls_to_grid, build_complete_time_axis


def test_spatial_boundaries_geohash_and_out_of_city() -> None:
    city = load_city_config("configs/city.yaml")
    tf = SpatialTransformer(city)

    rows = []
    for idx, (x, z) in enumerate([(0.0, 0.0), (99.999, 99.999), (100.0, 0.0), (300.0, 300.0)]):
        lat, lon = tf.unity_to_latlon(x, z)
        rows.append(
            {
                "call_id": f"c_{idx}",
                "origin_x_m": x,
                "origin_z_m": z,
                "origin_lat": lat,
                "origin_lon": lon,
            }
        )
    df = pd.DataFrame(rows)
    mapped = map_calls_to_zones(df, tf, use_latlon=False)
    assert mapped["mapped_zone_id"].tolist() == ["(0,0)", "(0,0)", "(0,1)", "(2,2)"]

    # Out of city coordinate must raise OutOfCityError
    bad_df = pd.DataFrame([{"call_id": "bad", "origin_x_m": 300.5, "origin_z_m": 10.0}])
    with pytest.raises(OutOfCityError):
        map_calls_to_zones(bad_df, tf, use_latlon=False)

    filtered = map_calls_to_zones(bad_df, tf, allow_out_of_city=True, use_latlon=False)
    assert len(filtered) == 0


def test_chronological_18_week_splits_and_boundary_exclusion() -> None:
    # Exact 18 weeks = 36,288 5-min bins
    splits = compute_chronological_splits(
        36_288, step_s=300, train_weeks=12, val_weeks=3, test_weeks=3
    )
    assert (splits.train_start, splits.train_end) == (0, 24_192)
    assert (splits.val_start, splits.val_end) == (24_192, 30_240)
    assert (splits.test_start, splits.test_end) == (30_240, 36_288)

    # Verify target-boundary exclusion on synthetic smoke dataset
    synth_cfg = load_synthetic_config("configs/synthetic_data.yaml")
    feat_cfg = read_yaml("configs/features.yaml")
    bundle = generate_dataset(synth_cfg, seed=20260501, mode="smoke")
    prep = preprocess_tables(
        bundle.calls_df,
        bundle.weather_df,
        bundle.events_df,
        bundle.traffic_df,
        bin_observations_df=bundle.bin_observations_df,
        start_time=bundle.metadata["start_time"],
        end_time=bundle.metadata["end_time"],
        features_cfg=feat_cfg,
    )
    assert prep.state.feature_schema_hash == FEATURE_SCHEMA_HASH
    validate_feature_tensor(prep.X_train)
    validate_feature_tensor(prep.X_val)
    validate_feature_tensor(prep.X_test)
    assert prep.X_train.shape[2] == NUM_FEATURES

    # Boundary anchors must be strictly excluded
    assert len(prep.excluded_boundary_anchors) == 10
    # Last train issued_at + 30m <= val_start_time
    val_start_dt = parse_kst_timestamp(prep.axis_df["bin_start"].iloc[prep.splits.val_start])
    last_train_issued = parse_kst_timestamp(prep.issued_at_train[-1])
    assert last_train_issued + timedelta(minutes=30) <= val_start_dt

    # Test split cannot leak into Train scaler: mutating test calls leaves train_state identical
    mutated_calls = bundle.calls_df.copy()
    test_start_dt = parse_kst_timestamp(prep.axis_df["bin_start"].iloc[prep.splits.test_start])
    # Duplicate test-period calls massively
    test_rows = mutated_calls[pd.to_datetime(mutated_calls["requested_at"]) >= test_start_dt]
    mutated_calls = pd.concat([mutated_calls, test_rows, test_rows], ignore_index=True)
    prep2 = preprocess_tables(
        mutated_calls,
        bundle.weather_df,
        bundle.events_df,
        bundle.traffic_df,
        bin_observations_df=bundle.bin_observations_df,
        start_time=bundle.metadata["start_time"],
        end_time=bundle.metadata["end_time"],
        features_cfg=feat_cfg,
    )
    assert prep2.state.mean == prep.state.mean
    assert prep2.state.std == prep.state.std
    assert prep2.state.train_medians == prep.state.train_medians


def test_zero_calls_vs_missingness_and_backward_only_imputation() -> None:
    city = load_city_config("configs/city.yaml")
    tf = SpatialTransformer(city)
    start = "2026-01-05T00:00:00+09:00"
    end = "2026-01-05T01:00:00+09:00"  # 12 bins
    axis = build_complete_time_axis(start, end, step_s=300)

    # 1 call in bin 0 zone (0,0), bin 1 is zero-call, bin 2 is missing telemetry
    lat, lon = tf.unity_to_latlon(50.0, 50.0)
    calls_df = pd.DataFrame(
        [
            {
                "call_id": "c_0",
                "requested_at": "2026-01-05T00:01:00+09:00",
                "origin_x_m": 50.0,
                "origin_z_m": 50.0,
                "origin_lat": lat,
                "origin_lon": lon,
                "origin_zone_id": "(0,0)",
            }
        ]
    )
    bin_obs = pd.DataFrame(
        [
            {"bin_start": axis["bin_start"].iloc[2], "zone_id": "(0,0)", "calls_missing": True},
        ]
    )
    _, counts, missing = aggregate_calls_to_grid(
        calls_df, start_time=start, end_time=end, bin_observations_df=bin_obs, tf=tf
    )
    assert counts[0, 0] == 1.0 and missing[0, 0] == 0.0
    assert counts[1, 0] == 0.0 and missing[1, 0] == 0.0  # genuine 0-call bin
    assert np.isnan(counts[2, 0]) and missing[2, 0] == 1.0  # missing collection bin

    # External weather missing at bin 1, valid at 0 & 2 -> forward-fill bin 0 (not 2!)
    weather_df = pd.DataFrame(
        [
            {
                "record_type": "observed",
                "valid_at": axis["bin_start"].iloc[0],
                "available_at": axis["bin_end"].iloc[0],
                "temp_c": 5.0,
                "precip_mm": 0.0,
                "is_missing": False,
            },
            {
                "record_type": "observed",
                "valid_at": axis["bin_start"].iloc[1],
                "available_at": axis["bin_end"].iloc[1],
                "temp_c": np.nan,
                "precip_mm": np.nan,
                "is_missing": True,
            },
            {
                "record_type": "observed",
                "valid_at": axis["bin_start"].iloc[2],
                "available_at": axis["bin_end"].iloc[2],
                "temp_c": 99.0,
                "precip_mm": 12.0,
                "is_missing": False,
            },
        ]
    )
    ext = join_external_as_of(axis, weather_df=weather_df)
    assert ext.weather_missing[1] == 1.0
    assert ext.temp_c[1] == 5.0  # backward-only ffill from bin 0, NOT 99.0 from bin 2!


def test_future_leakage_mutation_invariance_and_available_at_guard() -> None:
    synth_cfg = load_synthetic_config("configs/synthetic_data.yaml")
    feat_cfg = read_yaml("configs/features.yaml")
    bundle = generate_dataset(synth_cfg, seed=42, mode="smoke")
    prep = preprocess_tables(
        bundle.calls_df,
        bundle.weather_df,
        bundle.events_df,
        bundle.traffic_df,
        bin_observations_df=bundle.bin_observations_df,
        start_time=bundle.metadata["start_time"],
        end_time=bundle.metadata["end_time"],
        features_cfg=feat_cfg,
    )

    # Pick an as_of timestamp in the middle of the day (bin 100 end)
    as_of_str = str(prep.axis_df["bin_end"].iloc[100])
    as_of_dt = parse_kst_timestamp(as_of_str)

    clean_tensor = build_inference_tensor(
        as_of_dt,
        bundle.calls_df,
        weather_df=bundle.weather_df,
        events_df=bundle.events_df,
        traffic_df=bundle.traffic_df,
        bin_observations_df=bundle.bin_observations_df,
        state=prep.state,
    )

    # Mutate ALL future calls, future observed weather, future traffic, and future events (> as_of)
    mut_calls = bundle.calls_df.copy()
    future_call_mask = pd.to_datetime(mut_calls["requested_at"]) >= as_of_dt
    mut_calls.loc[future_call_mask, "origin_zone_id"] = "(2,2)"
    extra_future = mut_calls.loc[future_call_mask].copy()
    extra_future["call_id"] = extra_future["call_id"].astype(str) + "_dup"
    mut_calls = pd.concat([mut_calls, extra_future], ignore_index=True)

    mut_weather = bundle.weather_df.copy()
    w_future = pd.to_datetime(mut_weather["available_at"]) > as_of_dt
    mut_weather.loc[w_future, "temp_c"] = 55.5
    mut_weather.loc[w_future, "precip_mm"] = 99.0

    mut_traffic = bundle.traffic_df.copy()
    t_future = pd.to_datetime(mut_traffic["available_at"]) > as_of_dt
    mut_traffic.loc[t_future, "traffic_congestion_idx"] = 0.99

    mut_events = bundle.events_df.copy()
    if len(mut_events) > 0:
        e_future = pd.to_datetime(mut_events["available_at"]) > as_of_dt
        mut_events.loc[e_future, "intensity"] = 50.0

    mut_tensor = build_inference_tensor(
        as_of_dt,
        mut_calls,
        weather_df=mut_weather,
        events_df=mut_events,
        traffic_df=mut_traffic,
        bin_observations_df=bundle.bin_observations_df,
        state=prep.state,
    )
    assert np.array_equal(clean_tensor, mut_tensor)

    # Strict raise mode MUST raise FutureLeakageError when available_at > as_of is present
    future_w = pd.DataFrame(
        [
            {
                "record_type": "observed",
                "valid_at": format_kst_timestamp(as_of_dt + timedelta(minutes=5)),
                "available_at": format_kst_timestamp(as_of_dt + timedelta(minutes=10)),
                "temp_c": 20.0,
                "precip_mm": 0.0,
                "is_missing": False,
            }
        ]
    )
    with pytest.raises(FutureLeakageError):
        build_inference_tensor(
            as_of_dt,
            bundle.calls_df,
            weather_df=future_w,
            state=prep.state,
            strict_raise_on_future=True,
        )
