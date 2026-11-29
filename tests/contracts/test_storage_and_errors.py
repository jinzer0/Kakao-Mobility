"""Contract tests for storage helpers (JSON/JSONL/YAML/Parquet) and fail-closed manifests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from common.errors import InvalidLogError, NonFiniteValueError, RunStatus, SchemaValidationError
from common.features import FEATURE_SCHEMA_HASH
from common.storage import (
    dumps_strict_json,
    loads_strict_json,
    read_json,
    read_jsonl,
    read_parquet,
    read_yaml,
    sha256_canonical_json,
    sha256_file,
    write_json,
    write_jsonl,
    write_parquet,
    write_yaml,
)
from scripts.pipeline_contract import RunManifest, write_run_manifest


def test_strict_json_rejects_nan_and_infinity(tmp_path: Path) -> None:
    with pytest.raises(NonFiniteValueError):
        dumps_strict_json({"a": float("nan")})
    with pytest.raises(NonFiniteValueError):
        dumps_strict_json({"a": float("inf")})
    with pytest.raises(NonFiniteValueError):
        dumps_strict_json({"a": [1.0, float("-inf")]})

    with pytest.raises(NonFiniteValueError):
        loads_strict_json('{"a": NaN}')
    with pytest.raises(NonFiniteValueError):
        loads_strict_json('{"a": Infinity}')
    with pytest.raises(NonFiniteValueError):
        loads_strict_json('{"a": -Infinity}')

    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(NonFiniteValueError):
        read_json(bad_file)


def test_json_jsonl_yaml_parquet_roundtrip(tmp_path: Path) -> None:
    payload = {"run_id": "run_001", "values": [1, 2.5, 3], "ok": True}
    json_path = write_json(tmp_path / "sample.json", payload)
    assert read_json(json_path) == payload
    assert len(sha256_file(json_path)) == 64
    assert sha256_canonical_json(payload) == sha256_canonical_json(
        {"ok": True, "values": [1, 2.5, 3], "run_id": "run_001"}
    )

    records = [{"tick": 0, "v": 1.0}, {"tick": 1, "v": 2.0}]
    jsonl_path = write_jsonl(tmp_path / "sample.jsonl", records)
    assert read_jsonl(jsonl_path) == records

    yaml_path = write_yaml(tmp_path / "sample.yaml", payload)
    assert read_yaml(yaml_path) == payload

    df = pd.DataFrame({"zone_id": ["(0,0)", "(1,1)"], "calls": [3, 7]})
    pq_path = write_parquet(tmp_path / "sample.parquet", df)
    loaded = read_parquet(pq_path)
    assert loaded.equals(df)


def test_corrupt_jsonl_raises_invalid_log_error(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.jsonl"
    bad.write_text('{"tick": 0}\n{not valid json}\n', encoding="utf-8")
    with pytest.raises(InvalidLogError):
        read_jsonl(bad)

    non_dict = tmp_path / "list.jsonl"
    non_dict.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(InvalidLogError):
        read_jsonl(non_dict)


def test_invalid_json_syntax_raises_schema_error() -> None:
    with pytest.raises(SchemaValidationError):
        loads_strict_json("{bad")


def test_run_manifest_never_leaves_success_marker_on_failure(tmp_path: Path) -> None:
    ok_manifest = RunManifest(
        run_id="run_ok_01",
        stage="g0_test",
        status=RunStatus.SUCCEEDED,
        city_config_hash="a" * 64,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha="deadbeef",
        master_seed=1,
    )
    write_run_manifest(tmp_path, ok_manifest)
    assert (tmp_path / "run_manifest.json").exists()
    assert (tmp_path / "_SUCCEEDED").exists()

    failed_manifest = RunManifest(
        run_id="run_ok_01",
        stage="g0_test",
        status=RunStatus.FAILED,
        city_config_hash="a" * 64,
        feature_schema_hash=FEATURE_SCHEMA_HASH,
        git_sha="deadbeef",
        master_seed=1,
        error_message="simulated failure",
    )
    write_run_manifest(tmp_path, failed_manifest)
    assert (tmp_path / "run_manifest.json").exists()
    assert not (tmp_path / "_SUCCEEDED").exists()
