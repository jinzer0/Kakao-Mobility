"""Validate frozen G0 configs, hashes, and contract fixtures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common.errors import CONTRACT_VERSION
from common.features import FEATURE_SCHEMA_HASH, NUM_FEATURES
from common.replay import load_replay_log
from common.spatial import compute_city_config_hash, load_city_config
from common.storage import dumps_strict_json, read_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify G0 contracts, configs, and fixtures.")
    parser.add_argument("--city-config", default="configs/city.yaml")
    parser.add_argument("--scenario-config", default="configs/scenario_demo.yaml")
    parser.add_argument(
        "--replay-fixture",
        default="tests/contracts/fixtures/replay_sample.jsonl",
    )
    args = parser.parse_args(argv)

    city = load_city_config(args.city_config)
    city_hash = compute_city_config_hash(city)
    scenario = read_yaml(args.scenario_config)

    replay_path = Path(args.replay_fixture)
    replay_frames = 0
    if replay_path.exists():
        header, frames = load_replay_log(replay_path, expected_city_config_hash=city_hash)
        if not header.is_test_fixture:
            raise ValueError("Replay fixture must have is_test_fixture=True")
        replay_frames = len(frames)

    summary = {
        "contract_version": CONTRACT_VERSION,
        "city_name": city.city_name,
        "city_config_hash": city_hash,
        "feature_schema_hash": FEATURE_SCHEMA_HASH,
        "num_features": NUM_FEATURES,
        "scenario_name": scenario.get("scenario_name"),
        "replay_fixture_frames": replay_frames,
    }
    print(dumps_strict_json(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
