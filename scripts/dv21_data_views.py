"""Materialize the five DV21 TLC views; all target and grid intervals are [start, end).

Run with the project environment: python -m scripts.dv21_data_views --help.
Requires PyArrow (already declared in pyproject.toml). Run as a data custodian:
the source and the resulting root contain final-period data.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common.errors import SchemaValidationError
from common.storage import read_json, sha256_file, write_json

UTC: Final = timezone.utc
STEP_S: Final = 300
SOURCE_START: Final = datetime(2025, 5, 12, 5, tzinfo=UTC)
TRAIN_END: Final = datetime(2026, 5, 11, 5, tzinfo=UTC)
DEV_END: Final = datetime(2026, 6, 1, 5, tzinfo=UTC)
FINAL_END: Final = datetime(2026, 6, 22, 5, tzinfo=UTC)
EVAL_HISTORY: Final = timedelta(days=9)
SOURCE_METADATA_SHA256: Final = "833cec01dfa926085b59db1fc85a9813d1f89b04b34b8523116806e098ef9b66"
TABLES: Final = (
    ("calls", "requested_at", "total_calls"),
    ("bin_observations", "bin_start", "num_zone_time_rows"),
    ("weather", "valid_at", "num_weather_rows"),
    ("traffic", "timestamp", "num_traffic_rows"),
    ("events", "event_start", "num_events"),
)
INVARIANT_KEYS: Final = (
    "schema_version",
    "source",
    "is_synthetic",
    "mode",
    "seed",
    "timezone",
    "city_config_hash",
    "feature_schema_hash",
    "step_s",
    "num_zones",
)


@dataclass(frozen=True, slots=True)
class View:
    name: str
    start: datetime
    target_start: datetime
    end: datetime


def _views() -> tuple[View, ...]:
    train = []
    for weeks in (18, 26, 52):
        start = TRAIN_END - timedelta(weeks=weeks)
        train.append(View(f"train_{weeks}w", start, start, TRAIN_END))
    return (
        *train,
        View("dev", TRAIN_END - EVAL_HISTORY, TRAIN_END, DEV_END),
        View("final", DEV_END - EVAL_HISTORY, DEV_END, FINAL_END),
    )


def _bins(start: datetime, end: datetime) -> int:
    return (end - start) // timedelta(seconds=STEP_S)


def _utc_iso(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def _times(batch: pa.RecordBatch, column: str) -> pa.Array:
    """Compare in UTC without changing the source column's representation."""
    idx = batch.schema.get_field_index(column)
    if idx < 0:
        raise SchemaValidationError(f"Missing Parquet timestamp column: {column}")
    values = batch.column(idx)
    if values.null_count or (pa.types.is_timestamp(values.type) and values.type.tz is None):
        raise SchemaValidationError(f"{column} must contain non-null, offset-aware timestamps")
    if not (
        pa.types.is_timestamp(values.type)
        or pa.types.is_string(values.type)
        or pa.types.is_large_string(values.type)
    ):
        raise SchemaValidationError(f"Unsupported timestamp representation for {column}")
    result: pa.Array = values.cast(pa.timestamp("ns", tz="UTC"))
    return result


def _compare(kernel: str, left: pa.Array, right: pa.Array | pa.Scalar) -> pa.Array:
    result: pa.Array = pc.call_function(kernel, [left, right])
    return result


@dataclass(frozen=True, slots=True)
class BatchTimes:
    start: pa.Array
    available: pa.Array | None
    event_end: pa.Array | None
    observed_weather: pa.Array | None

    def mask(self, view: View) -> pa.Array:
        lo = pa.scalar(view.start, type=self.start.type)
        hi = pa.scalar(view.end, type=self.start.type)
        mask = _compare("less", self.start, hi)
        if self.event_end is not None:
            # Keep overlapping events unmodified, including those already in progress at lo.
            mask = _compare("and", mask, _compare("greater", self.event_end, lo))
        else:
            mask = _compare("and", mask, _compare("greater_equal", self.start, lo))
        if self.available is not None:
            # The final completed weather/traffic bin may become available at hi.
            limit = "less" if self.event_end is not None else "less_equal"
            mask = _compare("and", mask, _compare(limit, self.available, hi))
        if self.observed_weather is not None:
            mask = _compare("and", mask, self.observed_weather)
        return mask


def _batch_times(batch: pa.RecordBatch, column: str) -> BatchTimes:
    names = batch.schema.names
    return BatchTimes(
        start=_times(batch, column),
        available=_times(batch, "available_at") if "available_at" in names else None,
        event_end=_times(batch, "event_end") if column == "event_start" else None,
        # The canonical archive-derived pseudo-forecasts are not known-as-of records.
        observed_weather=_compare("equal", batch.column("record_type"), pa.scalar("observed"))
        if column == "valid_at"
        else None,
    )


def _write_table(source: Path, staged: Path, column: str) -> list[int]:
    """Scan each row group once; retain at most a bounded batch and one filtered copy."""
    views = _views()
    counts = [0] * len(views)
    with source.open("rb") as handle, ExitStack() as stack:
        reader = pq.ParquetFile(handle, pre_buffer=False)
        schema = reader.schema_arrow
        required = {column}
        if column in {"valid_at", "event_start", "timestamp"}:
            required.add("available_at")
        if column == "event_start":
            required.add("event_end")
        if column == "valid_at":
            required.add("record_type")
        if not required.issubset(schema.names):
            raise SchemaValidationError(
                f"{source.name} missing columns: {required - set(schema.names)}"
            )
        writers = [
            stack.enter_context(pq.ParquetWriter(staged / view.name / source.name, schema))
            for view in views
        ]
        for group in range(reader.num_row_groups):
            for batch in reader.iter_batches(
                row_groups=[group], batch_size=65_536, use_threads=False
            ):
                times = _batch_times(batch, column)
                for idx, (view, writer) in enumerate(zip(views, writers, strict=True)):
                    selected = batch.filter(times.mask(view))
                    if selected.num_rows:
                        writer.write_batch(selected)
                        counts[idx] += selected.num_rows
                    del selected
    return counts


def materialize_views(
    source_dir: Path, output_dir: Path, *, source_metadata_sha256: str = SOURCE_METADATA_SHA256
) -> None:
    """Verify source bytes and publish a new output root only after all five views succeed."""
    source_dir = source_dir.resolve()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output root already exists: {output_dir}")
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(source_dir):
        raise SchemaValidationError("Output root must be outside the source bundle")

    metadata_path = source_dir / "metadata.json"
    metadata_digest = sha256_file(metadata_path)
    if metadata_digest != source_metadata_sha256:
        raise SchemaValidationError(f"Source metadata SHA-256 mismatch: {metadata_digest}")
    source = read_json(metadata_path)
    bounds = (
        datetime.fromisoformat(source["start_time"]),
        datetime.fromisoformat(source["end_time"]),
    )
    if (
        bounds != (SOURCE_START, FINAL_END)
        or source["step_s"] != STEP_S
        or source["num_bins"] != _bins(SOURCE_START, FINAL_END)
    ):
        raise SchemaValidationError("Source must cover the canonical 58-week DV21 UTC grid")

    source_hashes = {}
    for table, _, _ in TABLES:
        path = source_dir / f"{table}.parquet"
        digest = sha256_file(path)
        if digest != source["file_hashes"].get(table):
            raise SchemaValidationError(f"Source SHA-256 mismatch: {path.name}")
        source_hashes[table] = digest

    views = _views()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".dv21-") as tmp:
        staged = Path(tmp) / "views"
        rows: list[dict[str, int]] = [{} for _ in views]
        for view in views:
            (staged / view.name).mkdir(parents=True)
        for table, column, count_key in TABLES:
            path = source_dir / f"{table}.parquet"
            counts = _write_table(path, staged, column)
            for row, count in zip(rows, counts, strict=True):
                row[count_key] = count
        for view, row in zip(views, rows, strict=True):
            target = staged / view.name
            num_bins = _bins(view.start, view.end)
            if row["num_zone_time_rows"] != num_bins * source["num_zones"]:
                raise SchemaValidationError(f"Incomplete bin observations in {view.name}")
            write_json(
                target / "metadata.json",
                {
                    **{key: source[key] for key in INVARIANT_KEYS},
                    **row,
                    "start_time": _utc_iso(view.start),
                    "end_time": _utc_iso(view.end),
                    "num_bins": num_bins,
                    "target_start_time": _utc_iso(view.target_start),
                    "target_end_time": _utc_iso(view.end),
                    "history_bins": _bins(view.start, view.target_start),
                    "view_name": view.name,
                    "file_hashes": {
                        table: sha256_file(target / f"{table}.parquet") for table, _, _ in TABLES
                    },
                    "source_provenance": {
                        "metadata_sha256": metadata_digest,
                        "file_hashes": source_hashes,
                        "start_time": _utc_iso(SOURCE_START),
                        "end_time": _utc_iso(FINAL_END),
                    },
                },
            )
        staged.rename(output_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="Must not already exist")
    parser.add_argument("--source-metadata-sha256", default=SOURCE_METADATA_SHA256)
    args = parser.parse_args(argv)
    materialize_views(
        args.source_dir, args.output_dir, source_metadata_sha256=args.source_metadata_sha256
    )


if __name__ == "__main__":
    main()
