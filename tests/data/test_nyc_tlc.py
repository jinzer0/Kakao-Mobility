"""Offline unit tests for real NYC TLC Yellow Taxi & Open-Meteo pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common.spatial import load_city_config
from common.storage import read_yaml
from data.nyc_tlc import (
    NYC_TZ,
    build_nyc_dataset_from_frames,
    load_nyc_config,
    parse_open_meteo_hourly,
    save_nyc_dataset_bundle,
)
from data.validate import validate_dataset_bundle, validate_dataset_dir
from module2_preprocessing.pipeline import preprocess_tables


def _make_mock_zone_lookup() -> pd.DataFrame:
    rows = [
        (68, "Manhattan", "East Chelsea", "Yellow Zone"),
        (90, "Manhattan", "Flatiron", "Yellow Zone"),
        (107, "Manhattan", "Gramercy", "Yellow Zone"),
        (48, "Manhattan", "Clinton East", "Yellow Zone"),
        (161, "Manhattan", "Midtown Center", "Yellow Zone"),
        (170, "Manhattan", "Murray Hill", "Yellow Zone"),
        (142, "Manhattan", "Lincoln Square East", "Yellow Zone"),
        (163, "Manhattan", "Midtown North", "Yellow Zone"),
        (237, "Manhattan", "Upper East Side South", "Yellow Zone"),
        (230, "Manhattan", "Times Sq/Theatre District", "Yellow Zone"),
        (138, "Queens", "LaGuardia Airport", "Airports"),
        (79, "Manhattan", "East Village", "Yellow Zone"),
    ]
    return pd.DataFrame(rows, columns=["LocationID", "Borough", "Zone", "service_zone"])


def _make_mock_weather_df(start_dt: datetime, hours: int, tmp_path: Path) -> pd.DataFrame:
    utc_start = start_dt.astimezone(timezone.utc)
    times = [(utc_start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00") for h in range(hours + 2)]
    payload = {
        "hourly": {
            "time": times,
            "temperature_2m": [2.5 + 0.2 * (h % 24) for h in range(len(times))],
            "precipitation": [0.0 if h % 7 != 0 else 1.4 for h in range(len(times))],
        }
    }
    json_path = tmp_path / "open_meteo_mock.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    return parse_open_meteo_hourly(json_path)


def test_nyc_tlc_pipeline_schema_validation_and_preprocessing(tmp_path: Path) -> None:
    cfg = load_nyc_config("configs/nyc_real_data.yaml")
    city = load_city_config("configs/city.yaml")
    lookup_df = _make_mock_zone_lookup()

    start_local = datetime(2025, 1, 6, 0, 0, tzinfo=NYC_TZ)
    weather_df = _make_mock_weather_df(start_local, hours=72, tmp_path=tmp_path)

    # Create deterministic mock TLC trips (naive NYC timestamps at us precision, plus surge)
    pu_ids = [68, 90, 107, 48, 161, 170, 142, 163, 237]
    do_ids = [161, 230, 138, 79, 68, 237, 142, 90, 107]
    records: list[dict[str, object]] = []
    for h in range(72):
        # Leave bin 0 of hour 0 empty in some zones so zero-call bins exist
        if h == 1:
            continue
        n_trips = 12 if h == 20 else 2
        for k in range(n_trips):
            pu = pu_ids[(h + k) % len(pu_ids)] if h != 20 else 161
            do = do_ids[(h + k) % len(do_ids)]
            minute_off = (k % 4) if h == 20 else ((k * 2) % 50)
            pu_dt = (start_local + timedelta(hours=h, minutes=minute_off, seconds=15)).replace(
                tzinfo=None
            )
            do_dt = pu_dt + timedelta(minutes=12)
            records.append(
                {
                    "pickup_epoch": int(pu_dt.replace(tzinfo=NYC_TZ).timestamp()),
                    "dropoff_epoch": int(do_dt.replace(tzinfo=NYC_TZ).timestamp()),
                    "pu_id": pu,
                    "do_id": do,
                    "trip_distance_mi": 1.8,
                }
            )
    trips_df = pd.DataFrame(records).sort_values(["pickup_epoch", "pu_id"]).reset_index(drop=True)

    bundle = build_nyc_dataset_from_frames(
        trips_df,
        lookup_df,
        weather_df,
        cfg,
        city=city,
        mode="smoke",
        hours=72,
    )
    assert bundle.metadata["is_synthetic"] is False
    assert bundle.metadata["source"] == "nyc_tlc_yellow_2025"
    assert bundle.metadata["num_bins"] == 72 * 12
    assert bundle.metadata["total_calls"] == len(trips_df)
    assert not bundle.calls_df["is_synthetic"].any()
    assert not bundle.calls_df["is_test_fixture"].any()

    # Validate via canonical validator
    report = validate_dataset_bundle(bundle, city=city, expected_num_bins=72 * 12)
    assert report.passed is True, report.errors

    # Save & validate directory
    out_dir = tmp_path / "nyc_smoke"
    save_nyc_dataset_bundle(bundle, out_dir, run_id="test_nyc_smoke")
    assert (out_dir / "_SUCCEEDED").exists()
    dir_report = validate_dataset_dir(out_dir, expected_num_bins=72 * 12)
    assert dir_report.passed is True, dir_report.errors

    # Preprocess with NYC features config (America/New_York timezone & US holidays)
    feat_cfg = read_yaml("configs/features_nyc.yaml")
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
    assert prep.state.timezone == "America/New_York"
    assert prep.X_train.shape[2] == 120
    assert np.all(np.isfinite(prep.X_train))
