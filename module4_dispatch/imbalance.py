"""Zone demand-supply imbalance pressure computation."""

from __future__ import annotations

from collections.abc import Mapping

from common.spatial import ZONE_IDS


def compute_zone_pressure(
    demand_30m: Mapping[str, float],
    capacity_30m: Mapping[str, float],
    *,
    smoothing_c: float = 1.0,
) -> dict[str, float]:
    """Compute pressure_z = max(0, D_z - C_z) / (C_z + smoothing_c) for each zone."""
    if smoothing_c <= 0.0:
        raise ValueError(f"smoothing_c must be > 0, got {smoothing_c}")
    pressures: dict[str, float] = {}
    for zid in ZONE_IDS:
        d_z = max(0.0, float(demand_30m.get(zid, 0.0)))
        c_z = max(0.0, float(capacity_30m.get(zid, 0.0)))
        shortage = max(0.0, d_z - c_z)
        pressures[zid] = float(shortage / (c_z + smoothing_c))
    return pressures
