"""Replay log builder and validator writing canonical common.replay JSONL."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from common.errors import CONTRACT_VERSION
from common.replay import (
    REPLAY_SCHEMA_VERSION,
    IncentiveReplayEvent,
    PassengerReplayState,
    ReplayFrame,
    ReplayHeader,
    SignalReplayState,
    VehicleReplayState,
    ZoneHudReplayState,
    load_replay_log,
    write_replay_log,
)
from common.spatial import ZONE_IDS, CityConfig, compute_city_config_hash


class ReplayRecorder:
    """Collects ordered ReplayFrames and exports strictly validated JSONL."""

    def __init__(
        self,
        *,
        run_id: str,
        policy_name: str,
        city_config: CityConfig,
        start_time: str,
        master_seed: int = 0,
        is_test_fixture: bool = False,
    ) -> None:
        self.city_config_hash = compute_city_config_hash(city_config)
        self.header = ReplayHeader(
            schema_version=REPLAY_SCHEMA_VERSION,
            contract_version=CONTRACT_VERSION,
            run_id=run_id,
            policy_name=policy_name,
            city_config_hash=self.city_config_hash,
            is_test_fixture=is_test_fixture,
            start_time=start_time,
            tick_duration_s=city_config.simulation_clock.tick_duration_s,
            master_seed=master_seed,
        )
        self._frames_by_tick: dict[int, ReplayFrame] = {}

    @property
    def frames(self) -> list[ReplayFrame]:
        return [self._frames_by_tick[t] for t in sorted(self._frames_by_tick)]

    def record_frame(
        self,
        *,
        tick: int,
        timestamp: str,
        vehicles: Sequence[VehicleReplayState],
        passengers: Sequence[PassengerReplayState],
        signals: Sequence[SignalReplayState],
        zone_hud: Sequence[ZoneHudReplayState],
        incentive_events: Sequence[IncentiveReplayEvent],
        total_waiting_calls: int,
        visible_passenger_pool_count: int,
        remaining_budget: float,
    ) -> ReplayFrame:
        """Create or replace the ReplayFrame for a given tick."""
        ordered_hud = sorted(zone_hud, key=lambda z: ZONE_IDS.index(z.zone_id))
        frame = ReplayFrame(
            event_id=f"evt_{tick:06d}",
            tick=tick,
            timestamp=timestamp,
            vehicles=sorted(vehicles, key=lambda v: v.vehicle_id),
            passengers=list(passengers),
            signals=sorted(signals, key=lambda s: s.signal_id),
            zone_hud=ordered_hud,
            incentive_events=list(incentive_events),
            total_waiting_calls=total_waiting_calls,
            visible_passenger_pool_count=visible_passenger_pool_count,
            remaining_budget=float(remaining_budget),
        )
        self._frames_by_tick[tick] = frame
        return frame

    def export(self, output_path: Path | str) -> Path:
        """Write JSONL replay log and validate roundtrip against common.replay."""
        out = write_replay_log(output_path, self.header, self.frames)
        load_replay_log(out, expected_city_config_hash=self.city_config_hash)
        return out
