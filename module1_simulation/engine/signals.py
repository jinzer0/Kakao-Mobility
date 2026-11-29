"""Deterministic traffic signal controller matching CityConfig and SignalReplayState."""

from __future__ import annotations

from typing import Literal

from common.replay import SignalReplayState
from common.spatial import CityConfig, TrafficSignalConfig

SignalColor = Literal["green", "yellow", "red"]


class SignalController:
    """Computes deterministic traffic signal phases from simulation elapsed seconds."""

    def __init__(self, city_config: CityConfig) -> None:
        self._signals: list[TrafficSignalConfig] = sorted(
            city_config.road_network.signals,
            key=lambda s: s.signal_id,
        )
        self._by_node: dict[str, TrafficSignalConfig] = {s.node_id: s for s in self._signals}
        self._tick_duration_s: int = city_config.simulation_clock.tick_duration_s

    @property
    def signals(self) -> list[TrafficSignalConfig]:
        return list(self._signals)

    def has_signal(self, node_id: str) -> bool:
        return node_id in self._by_node

    def state_for_signal(self, sig: TrafficSignalConfig, tick: int) -> SignalReplayState:
        """Compute SignalReplayState at integer simulation tick."""
        elapsed_s = tick * self._tick_duration_s
        phase_s = (elapsed_s + sig.offset_s) % sig.cycle_s

        ew_green_end = sig.ew_green_s
        ew_yellow_end = ew_green_end + sig.ew_yellow_s
        ns_green_end = ew_yellow_end + sig.ns_green_s

        ew_state: SignalColor
        ns_state: SignalColor
        if phase_s < ew_green_end:
            ew_state = "green"
            ns_state = "red"
            remaining_s = ew_green_end - phase_s
        elif phase_s < ew_yellow_end:
            ew_state = "yellow"
            ns_state = "red"
            remaining_s = ew_yellow_end - phase_s
        elif phase_s < ns_green_end:
            ew_state = "red"
            ns_state = "green"
            remaining_s = ns_green_end - phase_s
        else:
            ew_state = "red"
            ns_state = "yellow"
            remaining_s = sig.cycle_s - phase_s

        return SignalReplayState(
            signal_id=sig.signal_id,
            node_id=sig.node_id,
            ew_state=ew_state,
            ns_state=ns_state,
            remaining_s=int(remaining_s),
        )

    def axis_color_at_node(
        self,
        node_id: str,
        axis: Literal["NS", "EW"],
        tick: int,
    ) -> SignalColor:
        """Return signal color ('green', 'yellow', 'red') for the given road axis at node_id."""
        sig = self._by_node.get(node_id)
        if sig is None:
            return "green"
        state = self.state_for_signal(sig, tick)
        return state.ew_state if axis == "EW" else state.ns_state

    def all_states(self, tick: int) -> list[SignalReplayState]:
        """Return sorted SignalReplayState entries for all configured intersections."""
        return [self.state_for_signal(sig, tick) for sig in self._signals]
