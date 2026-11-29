"""Run manifest schema and fail-closed stage marker helper (V14)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from common.errors import CONTRACT_VERSION, RunStatus
from common.ids_time import ASIA_SEOUL, format_kst_timestamp, validate_run_id
from common.storage import write_json


class RunManifest(BaseModel):
    """Canonical run manifest recorded for every data, training, simulation, and export stage."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    stage: str
    status: RunStatus
    contract_version: str = CONTRACT_VERSION
    city_config_hash: str
    feature_schema_hash: str
    git_sha: str
    master_seed: int
    policy_name: str | None = None
    data_version: str | None = None
    model_version: str | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(
        default_factory=lambda: format_kst_timestamp(datetime.now(tz=ASIA_SEOUL))
    )
    error_message: str | None = None


def write_run_manifest(output_dir: Path | str, manifest: RunManifest) -> Path:
    """Write run_manifest.json and ONLY write _SUCCEEDED marker when status == SUCCEEDED.

    If status == FAILED, any stale _SUCCEEDED marker is removed so a failed run
    can never appear completed (V14).
    """
    validate_run_id(manifest.run_id)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = write_json(out / "run_manifest.json", manifest.model_dump(mode="json"))
    success_marker = out / "_SUCCEEDED"
    if manifest.status == RunStatus.SUCCEEDED:
        write_json(
            success_marker,
            {
                "run_id": manifest.run_id,
                "stage": manifest.stage,
                "status": manifest.status.value,
                "completed_at": manifest.created_at,
            },
        )
    else:
        success_marker.unlink(missing_ok=True)
    return manifest_path


def build_stage_error_payload(stage: str, exc: Exception) -> dict[str, Any]:
    """Structured error payload for fail-closed CLI exits."""
    return {
        "stage": stage,
        "status": RunStatus.FAILED.value,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }
