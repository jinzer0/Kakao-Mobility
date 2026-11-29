"""Frozen storage helpers: Parquet, JSONL, strict JSON (no NaN/Inf), YAML, and hashing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from common.errors import InvalidLogError, NonFiniteValueError, SchemaValidationError


def _reject_non_finite_constant(token: str) -> Any:
    raise NonFiniteValueError(f"Non-finite JSON constant is forbidden: {token!r}")


def assert_finite_structure(obj: Any, path: str = "$") -> None:
    """Recursively assert that no float in obj is NaN or +/-Infinity."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise NonFiniteValueError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_finite_structure(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_finite_structure(item, f"{path}[{idx}]")


def dumps_strict_json(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    """Serialize obj to JSON, strictly rejecting NaN and Infinity."""
    assert_finite_structure(obj)
    try:
        return json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            indent=indent,
            sort_keys=sort_keys,
        )
    except ValueError as exc:
        raise NonFiniteValueError(f"JSON serialization failed: {exc}") from exc


def loads_strict_json(text: str) -> Any:
    """Parse JSON text, strictly rejecting NaN, Infinity, and -Infinity."""
    try:
        parsed = json.loads(text, parse_constant=_reject_non_finite_constant)
    except NonFiniteValueError:
        raise
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid JSON syntax: {exc}") from exc
    assert_finite_structure(parsed)
    return parsed


def atomic_write_text(path: Path | str, content: str) -> Path:
    """Atomically write text content to path via temp file + rename."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def write_json(path: Path | str, obj: Any, *, indent: int = 2) -> Path:
    """Write strict JSON (rejecting NaN/Infinity) atomically."""
    text = dumps_strict_json(obj, indent=indent, sort_keys=True) + "\n"
    return atomic_write_text(path, text)


def read_json(path: Path | str) -> Any:
    """Read strict JSON (rejecting NaN/Infinity)."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"JSON file not found: {target}")
    return loads_strict_json(target.read_text(encoding="utf-8"))


def write_jsonl(path: Path | str, records: Iterable[Mapping[str, Any]]) -> Path:
    """Write strict JSONL records atomically (each line validated for finite numbers)."""
    lines: list[str] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise SchemaValidationError(f"JSONL record must be a mapping, got {type(record)}")
        lines.append(dumps_strict_json(dict(record), indent=None, sort_keys=True))
    content = "\n".join(lines) + ("\n" if lines else "")
    return atomic_write_text(path, content)


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read strict JSONL records, raising InvalidLogError on corrupt lines or non-finite values."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"JSONL file not found: {target}")
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = loads_strict_json(stripped)
        except (SchemaValidationError, NonFiniteValueError) as exc:
            raise InvalidLogError(f"Corrupt JSONL at {target}:{line_no}: {exc}") from exc
        if not isinstance(item, dict):
            raise InvalidLogError(
                f"Expected JSON object at {target}:{line_no}, got {type(item).__name__}"
            )
        records.append(item)
    return records


def write_yaml(path: Path | str, obj: Any) -> Path:
    """Write YAML atomically after asserting finite floats."""
    assert_finite_structure(obj)
    text = yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    return atomic_write_text(path, text)


def read_yaml(path: Path | str) -> Any:
    """Read YAML safely and validate finite floats."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"YAML file not found: {target}")
    parsed = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert_finite_structure(parsed)
    return parsed


def write_parquet(path: Path | str, df: pd.DataFrame) -> Path:
    """Write a pandas DataFrame to Parquet atomically using pyarrow."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, engine="pyarrow", index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_parquet(path: Path | str, *, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read a Parquet file into a pandas DataFrame using pyarrow."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Parquet file not found: {target}")
    cols = list(columns) if columns is not None else None
    return pd.read_parquet(target, engine="pyarrow", columns=cols)


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    target = Path(path)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_canonical_json(obj: Any) -> str:
    """Compute deterministic SHA-256 hex digest of canonical strict JSON."""
    payload = dumps_strict_json(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
