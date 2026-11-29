"""Contract tests for identifiers, Asia/Seoul time/ticks, 3x3 spatial grid, and Geohash."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from common.errors import DuplicateIdError, OutOfCityError, SchemaValidationError
from common.ids_time import (
    ASIA_SEOUL,
    SimulationClock,
    TimeBucket,
    ensure_unique_ids,
    floor_to_bucket,
    format_kst_timestamp,
    parse_kst_timestamp,
    parse_zone_id,
    validate_call_id,
    validate_run_id,
    validate_vehicle_id,
    validate_zone_id,
)
from common.spatial import (
    ZONE_IDS,
    SpatialTransformer,
    compute_city_config_hash,
    load_city_config,
)


def test_identifiers_and_duplicate_detection() -> None:
    assert validate_run_id("run_2026-05-01.a") == "run_2026-05-01.a"
    assert validate_call_id("call_001") == "call_001"
    assert validate_vehicle_id("taxi_01") == "taxi_01"
    assert validate_zone_id("(2,1)") == "(2,1)"
    assert parse_zone_id("(2,1)") == (2, 1)

    with pytest.raises(SchemaValidationError):
        validate_run_id("bad id with spaces")
    with pytest.raises(SchemaValidationError):
        validate_zone_id("(3,0)")
    with pytest.raises(DuplicateIdError):
        ensure_unique_ids(["taxi_01", "taxi_02", "taxi_01"], label="vehicle_id")


def test_time_buckets_and_simulation_clock() -> None:
    utc_dt = datetime(2026, 5, 1, 9, 0, 0, tzinfo=timezone.utc)
    kst_dt = parse_kst_timestamp(utc_dt)
    assert format_kst_timestamp(kst_dt) == "2026-05-01T18:00:00+09:00"

    with pytest.raises(SchemaValidationError):
        parse_kst_timestamp(datetime(2026, 5, 1, 18, 0, 0))  # naive forbidden

    bucket = TimeBucket(start=kst_dt, end=kst_dt + timedelta(seconds=300))
    assert bucket.duration_s == 300
    assert bucket.contains(kst_dt)  # inclusive start
    assert bucket.contains(kst_dt + timedelta(seconds=299))
    assert not bucket.contains(kst_dt + timedelta(seconds=300))  # exclusive end

    floored = floor_to_bucket(kst_dt + timedelta(seconds=145), step_s=300)
    assert floored == bucket

    clock = SimulationClock(start_time=kst_dt, tick_duration_s=1)
    assert clock.tick_to_iso(0) == "2026-05-01T18:00:00+09:00"
    assert clock.tick_to_iso(300) == "2026-05-01T18:05:00+09:00"
    assert clock.datetime_to_tick("2026-05-01T18:05:00+09:00") == 300
    with pytest.raises(SchemaValidationError):
        clock.datetime_to_tick("2026-05-01T17:59:59+09:00")
    with pytest.raises(SchemaValidationError):
        clock.tick_to_datetime(-1)


def test_city_config_and_spatial_roundtrip_and_boundaries() -> None:
    city = load_city_config("configs/city.yaml")
    h1 = compute_city_config_hash(city)
    h2 = compute_city_config_hash(load_city_config("configs/city.yaml"))
    assert h1 == h2 and len(h1) == 64
    assert tuple(city.grid.zone_order) == ZONE_IDS
    assert len(city.road_network.nodes) == 16
    assert len(city.road_network.edges) == 48
    assert len(city.road_network.signals) == 4
    assert len(city.road_network.stops) == 9

    tf = SpatialTransformer(city)
    tol = city.coordinate_transform.roundtrip_tolerance_m
    for x in (0.0, 50.0, 100.0, 150.0, 200.0, 299.5, 300.0):
        for z in (0.0, 50.0, 100.0, 150.0, 200.0, 299.5, 300.0):
            lat, lon = tf.unity_to_latlon(x, z)
            rx, rz = tf.latlon_to_unity(lat, lon)
            assert abs(rx - x) <= tol
            assert abs(rz - z) <= tol

    # Half-open [min, max) except upper edge inclusive
    assert tf.unity_to_zone_id(0.0, 0.0) == "(0,0)"
    assert tf.unity_to_zone_id(99.999, 99.999) == "(0,0)"
    assert tf.unity_to_zone_id(100.0, 0.0) == "(0,1)"
    assert tf.unity_to_zone_id(0.0, 100.0) == "(1,0)"
    assert tf.unity_to_zone_id(200.0, 200.0) == "(2,2)"
    assert tf.unity_to_zone_id(300.0, 300.0) == "(2,2)"

    # Out-of-city detection
    for bx, bz in ((-0.01, 10.0), (10.0, -0.01), (300.01, 10.0), (10.0, 300.01)):
        assert not tf.is_in_city(bx, bz)
        with pytest.raises(OutOfCityError):
            tf.unity_to_zone_id(bx, bz)

    # Geohash candidate indexing + exact rectangular confirmation
    lat, lon = tf.unity_to_latlon(150.0, 150.0)
    gh, exact_zone, candidates = tf.latlon_to_zone_via_geohash(lat, lon)
    assert len(gh) == city.coordinate_transform.geohash_precision
    assert exact_zone == "(1,1)"
    assert exact_zone in candidates
    assert len(tf.geohash_zone_index) >= 1

    # 4-connected neighbors
    assert tf.zone_neighbors("(0,0)") == ("(0,1)", "(1,0)")
    assert tf.zone_neighbors("(1,1)") == ("(0,1)", "(1,0)", "(1,2)", "(2,1)")

    # Verify timezone object works cleanly
    assert datetime(2026, 5, 1, 18, 0, tzinfo=ASIA_SEOUL).utcoffset() == timedelta(hours=9)


def test_spatial_four_edge_latlon_roundtrip_regression() -> None:
    """Regression test for T-02: all 4 city edges must survive float64 lat/lon roundtrip."""
    city = load_city_config("configs/city.yaml")
    tf = SpatialTransformer(city)

    edge_points = [
        *((0.0, float(z)) for z in range(0, 301, 30)),
        *((300.0, float(z)) for z in range(0, 301, 30)),
        *((float(x), 0.0) for x in range(0, 301, 30)),
        *((float(x), 300.0) for x in range(0, 301, 30)),
    ]
    for x, z in edge_points:
        expected_zone = tf.unity_to_zone_id(x, z)
        lat, lon = tf.unity_to_latlon(x, z)
        assert tf.latlon_to_zone_id(lat, lon) == expected_zone
        gh, via_gh_zone, candidates = tf.latlon_to_zone_via_geohash(lat, lon)
        assert len(gh) == city.coordinate_transform.geohash_precision
        assert via_gh_zone == expected_zone
        assert expected_zone in candidates

    # Genuine out-of-city points must still raise OutOfCityError
    for bx, bz in ((-0.01, 0.0), (300.01, 0.0), (0.0, -0.01), (0.0, 300.01)):
        lat, lon = tf.unity_to_latlon(bx, bz)
        with pytest.raises(OutOfCityError):
            tf.latlon_to_zone_id(lat, lon)
        with pytest.raises(OutOfCityError):
            tf.latlon_to_zone_via_geohash(lat, lon)
