"""Exercise the CLI on real multi-row-group Parquet files without loading real TLC data."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from common.errors import SchemaValidationError
from common.storage import read_json, read_parquet, write_json
from scripts.dv21_data_views import materialize_views

BOUNDS = {
    "train_18w": ("2026-01-05", "2026-01-05", "2026-05-11", 36_288, 0),
    "train_26w": ("2025-11-10", "2025-11-10", "2026-05-11", 52_416, 0),
    "train_52w": ("2025-05-12", "2025-05-12", "2026-05-11", 104_832, 0),
    "dev": ("2026-05-02", "2026-05-11", "2026-06-01", 8_640, 2_592),
    "final": ("2026-05-23", "2026-06-01", "2026-06-22", 8_640, 2_592),
}


def _z(day: str) -> str:
    return f"{day}T05:00:00Z"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _table(names: str, rows: list[tuple[str, ...]]) -> pa.Table:
    return pa.table(dict(zip(names.split(), zip(*rows, strict=True), strict=True)))


@pytest.fixture(scope="module")
def source_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = tmp_path_factory.mktemp("dv21-source")
    calls = _table(
        "call_id requested_at",
        [
            ("source_first", _z("2025-05-12")),
            ("fold_edt", "2025-11-02T01:30:00-04:00"),
            ("fold_est", "2025-11-02T01:30:00-05:00"),
            ("first_26", "2025-11-10T00:00:00-05:00"),
            ("last_before_18", "2026-01-04T23:59:59.999999999-05:00"),
            ("first_18", "2026-01-05T00:00:00-05:00"),
            ("before_dev_context", "2026-05-02T04:59:59Z"),
            ("dev_context", _z("2026-05-02")),
            ("last_train", "2026-05-11T00:59:59-04:00"),
            ("first_dev", "2026-05-11T01:00:00-04:00"),
            ("before_final_context", "2026-05-23T04:59:59Z"),
            ("final_context", _z("2026-05-23")),
            ("last_dev", "2026-06-01T04:59:59Z"),
            ("first_final", _z("2026-06-01")),
            ("last_final", "2026-06-22T04:59:59Z"),
            ("end_exclusive", _z("2026-06-22")),
        ],
    )
    weather = _table(
        "id record_type valid_at available_at",
        [
            ("completed", "observed", "2026-05-11T04:55:00Z", _z("2026-05-11")),
            ("late", "observed", "2026-05-11T04:55:00Z", "2026-05-11T05:05:00Z"),
            ("next", "observed", _z("2026-05-11"), "2026-05-11T05:05:00Z"),
            ("pseudo", "forecast", "2026-05-11T04:55:00Z", "2026-05-11T04:30:00Z"),
        ],
    )
    traffic = _table(
        "id timestamp available_at",
        [
            ("completed", "2026-05-11T04:55:00Z", _z("2026-05-11")),
            ("late", "2026-05-11T04:55:00Z", "2026-05-11T05:05:00Z"),
            ("next", _z("2026-05-11"), "2026-05-11T05:05:00Z"),
        ],
    )
    events = _table(
        "id event_start event_end available_at",
        [
            ("touch_history", "2026-05-02T04:00:00Z", _z("2026-05-02"), _z("2026-05-01")),
            ("overlap_history", "2026-05-02T04:30:00Z", "2026-05-02T05:30:00Z", _z("2026-05-01")),
            ("known_later_bin", "2026-05-11T04:55:00Z", "2026-05-11T05:30:00Z", _z("2026-05-10")),
            ("late", "2026-05-11T04:55:00Z", "2026-05-11T05:30:00Z", _z("2026-05-11")),
            ("next", _z("2026-05-11"), "2026-05-11T05:30:00Z", _z("2026-05-10")),
            ("touch_dev_end", _z("2026-06-01"), "2026-06-01T05:30:00Z", _z("2026-05-31")),
        ],
    )
    start = datetime.fromisoformat("2025-05-12T01:00:00-04:00")
    starts = [start + timedelta(minutes=5 * bin_idx) for bin_idx in range(116_928)]
    telemetry = pa.table(
        {"bin_start": pa.array(starts, type=pa.timestamp("us", tz="America/New_York"))}
    ).replace_schema_metadata({b"fixture": b"timezone-preservation"})
    tables = {
        "calls": calls,
        "weather": weather,
        "traffic": traffic,
        "events": events,
        "bin_observations": telemetry,
    }
    for name, table in tables.items():
        pq.write_table(
            table,
            source / f"{name}.parquet",
            row_group_size=32_768 if name == "bin_observations" else 2,
        )
    write_json(
        source / "metadata.json",
        {
            "start_time": "2025-05-12T01:00:00-04:00",
            "end_time": "2026-06-22T01:00:00-04:00",
            "step_s": 300,
            "num_bins": 116_928,
            "num_zones": 1,
            "schema_version": "1.0.0",
            "source": "dv21-boundary-fixture",
            "is_synthetic": False,
            "mode": "full",
            "seed": 123,
            "timezone": "America/New_York",
            "city_config_hash": "fixture-city",
            "feature_schema_hash": "fixture-features",
            "file_hashes": {name: _digest(source / f"{name}.parquet") for name in tables},
            "table_hashes": {"calls_sha256": "source-only-logical-hash"},
        },
    )
    return source


@pytest.fixture(scope="module")
def materialized(source_bundle: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("dv21-output") / "views"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.dv21_data_views",
            "--source-dir",
            str(source_bundle),
            "--output-dir",
            str(output),
            "--source-metadata-sha256",
            _digest(source_bundle / "metadata.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    return output


def test_grid_metadata_and_call_targets_are_half_open(materialized: Path) -> None:
    tail = ["first_18", "before_dev_context", "dev_context", "last_train"]
    expected = {
        "train_18w": tail,
        "train_26w": ["first_26", "last_before_18", *tail],
        "train_52w": ["source_first", "fold_edt", "fold_est", "first_26", "last_before_18", *tail],
        "dev": [
            "dev_context",
            "last_train",
            "first_dev",
            "before_final_context",
            "final_context",
            "last_dev",
        ],
        "final": ["final_context", "last_dev", "first_final", "last_final"],
    }
    assert {path.name for path in materialized.iterdir()} == set(BOUNDS)
    for name, (lo, target_lo, hi, bins, history) in BOUNDS.items():
        directory = materialized / name
        meta = read_json(directory / "metadata.json")
        assert (meta["start_time"], meta["end_time"]) == (_z(lo), _z(hi))
        assert (meta["target_start_time"], meta["target_end_time"]) == (_z(target_lo), _z(hi))
        assert (meta["num_bins"], meta["history_bins"], meta["num_zone_time_rows"]) == (
            bins,
            history,
            bins,
        )
        assert pq.ParquetFile(directory / "bin_observations.parquet").metadata.num_rows == bins
        calls = read_parquet(directory / "calls.parquet")
        assert calls["call_id"].tolist() == expected[name]
        assert meta["total_calls"] == len(expected[name])
    original = read_parquet(materialized / "train_52w" / "calls.parquet")
    assert original.loc[original["call_id"].str.startswith("fold"), "requested_at"].tolist() == [
        "2025-11-02T01:30:00-04:00",
        "2025-11-02T01:30:00-05:00",
    ]


def test_external_availability_and_half_open_event_overlap(materialized: Path) -> None:
    train = materialized / "train_18w"
    dev = materialized / "dev"
    final = materialized / "final"
    for table in ("weather", "traffic"):
        assert read_parquet(train / f"{table}.parquet")["id"].tolist() == ["completed"]
        assert read_parquet(dev / f"{table}.parquet")["id"].tolist() == [
            "completed",
            "late",
            "next",
        ]
    assert read_parquet(train / "events.parquet")["id"].tolist() == [
        "touch_history",
        "overlap_history",
        "known_later_bin",
    ]
    assert read_parquet(dev / "events.parquet")["id"].tolist() == [
        "overlap_history",
        "known_later_bin",
        "late",
        "next",
    ]
    assert read_parquet(final / "events.parquet")["id"].tolist() == ["touch_dev_end"]


def test_provenance_hashes_and_arrow_schema_are_preserved(
    source_bundle: Path, materialized: Path
) -> None:
    source_meta = source_bundle / "metadata.json"
    directory = materialized / "final"  # Includes empty weather and traffic tables.
    meta = read_json(directory / "metadata.json")
    assert "table_hashes" not in meta  # Whole-source logical hashes are not view hashes.
    assert meta["source_provenance"]["metadata_sha256"] == _digest(source_meta)
    assert meta["city_config_hash"] == "fixture-city"
    assert meta["feature_schema_hash"] == "fixture-features"
    assert meta["timezone"] == "America/New_York"
    for path in source_bundle.glob("*.parquet"):
        output = directory / path.name
        assert meta["source_provenance"]["file_hashes"][path.stem] == _digest(path)
        assert meta["file_hashes"][path.stem] == _digest(output)
        assert pq.read_schema(output).equals(pq.read_schema(path), check_metadata=True)


@pytest.mark.parametrize("tampered", ["metadata.json", "traffic.parquet"])
def test_hash_mismatch_leaves_no_output(source_bundle: Path, tmp_path: Path, tampered: str) -> None:
    copy = tmp_path / "source"
    shutil.copytree(source_bundle, copy)
    digest = _digest(copy / "metadata.json")
    with (copy / tampered).open("ab") as stream:
        stream.write(b"\n")
    output = tmp_path / "views"
    with pytest.raises(SchemaValidationError, match="SHA-256 mismatch"):
        materialize_views(copy, output, source_metadata_sha256=digest)
    assert not output.exists()
