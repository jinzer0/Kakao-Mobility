"""Policy D: Spatiotemporal Value Network (SMDP TD-learning) + Exact Bipartite Dispatch."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import linear_sum_assignment
from torch import nn

from common.errors import NoRouteError, OutOfCityError, SchemaValidationError
from common.features import NUM_ZONES
from common.ids_time import parse_kst_timestamp, parse_zone_id
from common.protocols import (
    CallRecord,
    DispatchAssignment,
    DispatchPolicy,
    FleetSnapshot,
    ForecastBatch,
    ForecastProvider,
    PassengerStatus,
    PolicyProposal,
    RepositionProposal,
    TaxiStatus,
    VehicleRole,
    VehicleSnapshot,
)
from common.rng import KeyedRandomContext
from common.spatial import ZONE_IDS, ZONE_INDEX, CityConfig, compute_city_config_hash
from common.storage import read_json, write_json
from module1_simulation.engine.roads import RoadGraph, RoadLocation
from module1_simulation.engine.vehicles import build_default_fleet, fully_blocked_edges
from module1_simulation.engine.world import EngineConfig, TrafficWorld
from module4_dispatch.driver_response import DriverResponseConfig, evaluate_driver_acceptance
from module4_dispatch.imbalance import compute_zone_pressure
from module4_dispatch.matching import MatchingResult
from module4_dispatch.supply import SupplyDemandEstimate, estimate_supply_and_demand

RL_ZONE_FEATURE_NAMES: tuple[str, ...] = (
    "demand_30m_norm",
    "capacity_30m_norm",
    "pressure_norm",
    "waiting_calls_norm",
    "neighbor_avg_demand_norm",
    "neighbor_avg_capacity_norm",
    "remaining_budget_ratio",
    "sin_hour",
    "cos_hour",
    "zone_row_norm",
    "zone_col_norm",
)
RL_NUM_ZONE_FEATURES: int = len(RL_ZONE_FEATURE_NAMES)

# 4-connected neighbors on 3x3 city grid
_ZONE_NEIGHBORS: dict[str, tuple[str, ...]] = {}
_ZONE_COORDS_NORM: dict[str, tuple[float, float]] = {}
for _zid in ZONE_IDS:
    _r, _c = parse_zone_id(_zid)
    _ZONE_COORDS_NORM[_zid] = (_r / 2.0, _c / 2.0)
    _nbrs: list[str] = []
    for _nr, _nc in ((_r - 1, _c), (_r + 1, _c), (_r, _c - 1), (_r, _c + 1)):
        if 0 <= _nr < 3 and 0 <= _nc < 3:
            _nbrs.append(f"({_nr},{_nc})")
    _ZONE_NEIGHBORS[_zid] = tuple(_nbrs)


class RLValueConfig(BaseModel):
    """Hyperparameters for Policy D value-based bipartite matching & gated repositioning."""

    model_config = ConfigDict(extra="forbid")

    gamma: float = Field(gt=0.0, le=1.0, default=0.92)
    base_reward: float = Field(default=5.0)
    eta_weight: float = Field(ge=0.0, default=0.08)
    wait_urgency_weight: float = Field(ge=0.0, default=0.0)
    aging_linear_weight: float = Field(ge=0.0, default=0.004)
    aging_quadratic_weight: float = Field(ge=0.0, default=0.8)
    aging_max_wait_s: float = Field(gt=0.0, default=300.0)
    value_diff_clip: float = Field(gt=0.0, default=1.0)
    gamma_trip: float = Field(gt=0.0, le=1.0, default=0.92)
    gamma_move: float = Field(gt=0.0, le=1.0, default=0.92)
    move_cost_per_m: float = Field(ge=0.0, default=0.0008)
    value_gate_threshold: float = Field(ge=0.0, default=0.05)
    low_demand_zone_threshold: float = Field(ge=0.0, default=6.0)
    low_demand_gate_boost: float = Field(ge=0.0, default=0.35)
    incentive_scale: float = Field(ge=0.0, default=2000.0)
    crowding_penalty: float = Field(ge=0.0, default=0.35)


class ZoneValueNetwork(nn.Module):
    """Lightweight PyTorch MLP V(z, t) mapping 11 zone features -> scalar value."""

    def __init__(self, input_dim: int = RL_NUM_ZONE_FEATURES, hidden_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out.squeeze(-1)

    def predict_zone_values(
        self,
        zone_feature_matrix: np.ndarray,
        *,
        device: torch.device | None = None,
    ) -> dict[str, float]:
        """Run fast inference on [9, 11] zone features and return {zone_id: V(z)}."""
        if zone_feature_matrix.shape != (NUM_ZONES, self.input_dim):
            raise SchemaValidationError(
                f"Expected shape ({NUM_ZONES}, {self.input_dim}), got {zone_feature_matrix.shape}"
            )
        target_device = device if device is not None else next(self.parameters()).device
        with torch.no_grad():
            tensor = torch.from_numpy(
                np.asarray(zone_feature_matrix, dtype=np.float32)
            ).to(target_device)
            vals = self.forward(tensor).detach().cpu().numpy().astype(np.float64)
        if not np.all(np.isfinite(vals)):
            raise SchemaValidationError("ZoneValueNetwork produced non-finite values")
        return {zid: float(vals[idx]) for idx, zid in enumerate(ZONE_IDS)}


def save_value_checkpoint(
    output_dir: Path | str,
    model: ZoneValueNetwork,
    *,
    city_config_hash: str,
    train_seeds: Sequence[int],
    hyperparams: Mapping[str, Any],
    training_loss_history: Sequence[Mapping[str, Any] | float],
    rl_config: RLValueConfig | None = None,
    model_version: str = "rl_value_smdp_v2",
    extra_meta: Mapping[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save ZoneValueNetwork weights (value_net.pt) and metadata (value_meta.json)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_path = out_dir / "value_net.pt"
    payload = {
        "input_dim": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "model_state_dict": model.state_dict(),
    }
    torch.save(payload, net_path)

    resolved_rl_cfg = rl_config if rl_config is not None else RLValueConfig()
    meta: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_version": model_version,
        "is_rl_checkpoint": True,
        "city_config_hash": city_config_hash,
        "feature_names": list(RL_ZONE_FEATURE_NAMES),
        "input_dim": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "train_seeds": [int(s) for s in train_seeds],
        "rl_value_config": resolved_rl_cfg.model_dump(),
        "hyperparams": dict(hyperparams),
        "training_loss_history": list(training_loss_history),
    }
    if extra_meta:
        meta.update(dict(extra_meta))
    meta_path = write_json(out_dir / "value_meta.json", meta)
    return net_path, meta_path


def load_value_checkpoint(
    checkpoint_dir: Path | str,
    *,
    expected_city_config_hash: str | None = None,
    device: str = "cpu",
) -> tuple[ZoneValueNetwork, dict[str, Any]]:
    """Load trained ZoneValueNetwork and validate metadata & city_config_hash."""
    cdir = Path(checkpoint_dir)
    net_path = cdir / "value_net.pt"
    meta_path = cdir / "value_meta.json"
    if not net_path.exists():
        raise FileNotFoundError(f"Missing RL value checkpoint: {net_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing RL value metadata: {meta_path}")

    meta = read_json(meta_path)
    if meta.get("is_rl_checkpoint") is not True:
        raise SchemaValidationError(
            f"Invalid RL checkpoint metadata (is_rl_checkpoint!=true): {cdir}"
        )
    if (
        expected_city_config_hash is not None
        and meta.get("city_config_hash") != expected_city_config_hash
    ):
        raise SchemaValidationError(
            f"RL checkpoint city_config_hash mismatch: {meta.get('city_config_hash')} != "
            f"{expected_city_config_hash}"
        )

    ckpt = torch.load(net_path, map_location="cpu", weights_only=True)
    input_dim = int(ckpt.get("input_dim", RL_NUM_ZONE_FEATURES))
    hidden_dim = int(ckpt.get("hidden_dim", 64))
    model = ZoneValueNetwork(input_dim=input_dim, hidden_dim=hidden_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(torch.device(device))
    model.eval()
    return model, meta


def _parse_local_hour(ts_str: str) -> float:
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        dt = parse_kst_timestamp(ts_str)
    return float(dt.hour + dt.minute / 60.0 + dt.second / 3600.0)


def extract_zone_features(
    snapshot: FleetSnapshot,
    waiting_calls: Sequence[CallRecord],
    supply_est: SupplyDemandEstimate,
    pressures: Mapping[str, float],
    *,
    total_budget: float = 50000.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute normalized 11-dim zone feature vectors for all 9 zones at snapshot time."""
    waiting_counts: dict[str, int] = {zid: 0 for zid in ZONE_IDS}
    for call in waiting_calls:
        if call.origin_zone_id in waiting_counts:
            waiting_counts[call.origin_zone_id] += 1

    budget_ratio = float(
        np.clip(snapshot.remaining_budget / max(float(total_budget), 1.0), 0.0, 1.0)
    )
    hour_f = _parse_local_hour(snapshot.timestamp)
    sin_hour = math.sin(2.0 * math.pi * hour_f / 24.0)
    cos_hour = math.cos(2.0 * math.pi * hour_f / 24.0)

    matrix = np.zeros((NUM_ZONES, RL_NUM_ZONE_FEATURES), dtype=np.float32)
    by_zone: dict[str, np.ndarray] = {}

    for idx, zid in enumerate(ZONE_IDS):
        d_z = max(0.0, float(supply_est.demand_30m.get(zid, 0.0))) / 10.0
        c_z = max(0.0, float(supply_est.capacity_30m.get(zid, 0.0))) / 5.0
        p_z = max(0.0, float(pressures.get(zid, 0.0))) / 5.0
        w_z = float(waiting_counts[zid]) / 5.0

        nbrs = _ZONE_NEIGHBORS[zid]
        nbr_d_vals = [max(0.0, float(supply_est.demand_30m.get(n, 0.0))) for n in nbrs]
        nbr_c_vals = [max(0.0, float(supply_est.capacity_30m.get(n, 0.0))) for n in nbrs]
        nbr_d = float(np.mean(nbr_d_vals)) / 10.0
        nbr_c = float(np.mean(nbr_c_vals)) / 5.0
        row_norm, col_norm = _ZONE_COORDS_NORM[zid]

        feat = np.array(
            [
                d_z,
                c_z,
                p_z,
                w_z,
                nbr_d,
                nbr_c,
                budget_ratio,
                sin_hour,
                cos_hour,
                row_norm,
                col_norm,
            ],
            dtype=np.float32,
        )
        matrix[idx] = feat
        by_zone[zid] = feat

    return by_zone, matrix


def solve_value_bipartite_dispatch(
    snapshot: FleetSnapshot,
    waiting_calls: Sequence[CallRecord],
    road_graph: RoadGraph,
    zone_values: Mapping[str, float],
    *,
    max_pickup_eta_s: float = 600.0,
    blocked_edges: set[str] | None = None,
    taxi_speed_mps: float = 13.89,
    base_reward: float = 5.0,
    eta_weight: float = 0.08,
    wait_urgency_weight: float = 0.0,
    aging_linear_weight: float = 0.004,
    aging_quadratic_weight: float = 0.8,
    aging_max_wait_s: float = 300.0,
    gamma_trip: float = 0.92,
    value_diff_clip: float = 1.0,
) -> MatchingResult:
    """Solve exact max-weight bipartite matching (Waiting Calls x Idle Taxis)."""
    result = MatchingResult()
    if not waiting_calls:
        return result

    idle_taxis: list[VehicleSnapshot] = sorted(
        [
            v
            for v in snapshot.vehicles
            if v.role == VehicleRole.TAXI
            and v.status == TaxiStatus.IDLE
            and v.assigned_call_id is None
        ],
        key=lambda v: v.vehicle_id,
    )
    if not idle_taxis:
        return result

    ordered_calls = sorted(waiting_calls, key=lambda c: (c.requested_at, c.call_id))
    valid_calls: list[tuple[CallRecord, RoadLocation]] = []
    for call in ordered_calls:
        if not road_graph.spatial.is_in_city(call.origin_x_m, call.origin_z_m):
            result.rejected_calls[call.call_id] = "out_of_city_origin"
            continue
        if not road_graph.spatial.is_in_city(call.dest_x_m, call.dest_z_m):
            result.rejected_calls[call.call_id] = "out_of_city_dest"
            continue
        try:
            pickup_loc = road_graph.coords_to_location(
                call.origin_x_m,
                call.origin_z_m,
                preferred_zone_id=call.origin_zone_id,
            )
            dropoff_loc = road_graph.coords_to_location(
                call.dest_x_m,
                call.dest_z_m,
                preferred_zone_id=call.dest_zone_id,
            )
            road_graph.plan_route(
                pickup_loc,
                dropoff_loc,
                speed_mps=taxi_speed_mps,
                blocked_edges=blocked_edges,
            )
        except (OutOfCityError, NoRouteError):
            result.rejected_calls[call.call_id] = "no_route_trip"
            continue
        valid_calls.append((call, pickup_loc))

    if not valid_calls:
        return result

    n_calls = len(valid_calls)
    n_taxis = len(idle_taxis)
    # Pad with one unassigned dummy column per call so feasible max-cardinality matching exists
    unassigned_cost = 1e4
    infeasible_cost = 1e9
    cost_matrix = np.full((n_calls, n_taxis + n_calls), infeasible_cost, dtype=np.float64)
    eta_lookup: dict[tuple[int, int], float] = {}

    snap_dt = parse_kst_timestamp(snapshot.timestamp)

    for c_idx, (call, pickup_loc) in enumerate(valid_calls):
        # Allow leaving call unassigned if no feasible taxi exists
        cost_matrix[c_idx, n_taxis + c_idx] = unassigned_cost + 1e-6 * c_idx
        req_dt = parse_kst_timestamp(call.requested_at)
        elapsed_wait_s = max(0.0, (snap_dt - req_dt).total_seconds())
        wait_ratio = min(2.0, elapsed_wait_s / max(aging_max_wait_s, 1.0))
        aging_bonus = (
            aging_linear_weight * elapsed_wait_s
            + aging_quadratic_weight * (wait_ratio**2)
            + wait_urgency_weight * elapsed_wait_s
        )
        v_dropoff = float(zone_values.get(call.dest_zone_id, 0.0))

        for t_idx, taxi in enumerate(idle_taxis):
            taxi_loc = RoadLocation(edge_id=taxi.edge_id, offset_m=taxi.offset_m)
            try:
                plan = road_graph.plan_route(
                    taxi_loc,
                    pickup_loc,
                    speed_mps=taxi_speed_mps,
                    blocked_edges=blocked_edges,
                )
            except NoRouteError:
                continue
            eta_s = float(plan.estimated_time_s)
            if eta_s > max_pickup_eta_s:
                continue
            v_origin = float(zone_values.get(taxi.zone_id, 0.0))
            value_diff = float(
                np.clip(gamma_trip * v_dropoff - v_origin, -value_diff_clip, value_diff_clip)
            )
            pickup_score = (
                base_reward
                - eta_weight * eta_s
                + aging_bonus
                + value_diff
            )
            # Clamp score away from unassigned_cost so every feasible dispatch beats unassigned
            bounded_score = float(np.clip(pickup_score, -5000.0, 5000.0))
            tie = 1e-9 * (c_idx * 100 + t_idx)
            cost_matrix[c_idx, t_idx] = -bounded_score + tie
            eta_lookup[(c_idx, t_idx)] = eta_s

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    chosen_pairs: list[tuple[str, str, float]] = []
    for r, c in zip(row_ind, col_ind, strict=True):
        r_i, c_i = int(r), int(c)
        if c_i < n_taxis and (r_i, c_i) in eta_lookup:
            call = valid_calls[r_i][0]
            taxi = idle_taxis[c_i]
            chosen_pairs.append((call.call_id, taxi.vehicle_id, eta_lookup[(r_i, c_i)]))

    chosen_pairs.sort(key=lambda item: (item[0], item[1]))
    for call_id, vid, eta_s in chosen_pairs:
        result.assignments.append(
            DispatchAssignment(
                call_id=call_id,
                vehicle_id=vid,
                estimated_pickup_s=float(eta_s),
            )
        )
        result.assigned_vehicle_ids.add(vid)
    return result


@dataclass(frozen=True)
class ValueRepositionCandidate:
    """Candidate RL value-gated idle-taxi repositioning move."""

    vehicle_id: str
    target_zone_id: str
    eta_s: float
    distance_m: float
    net_value_advantage: float
    pressure_before: float


def plan_value_gated_repositions(
    snapshot: FleetSnapshot,
    road_graph: RoadGraph,
    zone_values: Mapping[str, float],
    pressures: Mapping[str, float],
    *,
    exclude_vehicle_ids: set[str] | None = None,
    gamma_move: float = 0.92,
    move_cost_per_m: float = 0.0008,
    value_gate_threshold: float = 0.05,
    crowding_penalty: float = 0.35,
    max_distance_m: float = 400.0,
    max_vehicles: int = 2,
    blocked_edges: set[str] | None = None,
    taxi_speed_mps: float = 13.89,
) -> list[ValueRepositionCandidate]:
    """Solve augmented bipartite matching: Remaining Idle Taxis x ({Hold_i} U {Target Zones}).

    A taxi only receives a reposition proposal if a target zone strictly beats explicit Hold (0.0).
    """
    if max_vehicles <= 0:
        return []

    excluded = exclude_vehicle_ids or set()
    eligible_taxis = sorted(
        [
            v
            for v in snapshot.vehicles
            if v.role == VehicleRole.TAXI
            and v.status == TaxiStatus.IDLE
            and v.assigned_call_id is None
            and v.vehicle_id not in excluded
            and snapshot.tick >= v.cooldown_until_tick
        ],
        key=lambda v: v.vehicle_id,
    )
    if not eligible_taxis:
        return []

    slots_per_zone = min(len(eligible_taxis), max(1, max_vehicles))
    zone_slots: list[tuple[str, int]] = [
        (zid, s_idx) for zid in ZONE_IDS for s_idx in range(slots_per_zone)
    ]
    n_taxis = len(eligible_taxis)
    n_slots = len(zone_slots)
    large_infeasible = 1e6
    # Columns [0 .. n_slots-1] are target zone slots; [n_slots .. n_slots+n_taxis-1] are Hold_i
    cost_matrix = np.full((n_taxis, n_slots + n_taxis), large_infeasible, dtype=np.float64)
    meta: dict[tuple[int, int], ValueRepositionCandidate] = {}

    for i, taxi in enumerate(eligible_taxis):
        # Explicit Hold column for taxi i has score 0.0 (cost 0.0)
        cost_matrix[i, n_slots + i] = 0.0
        v_origin = float(zone_values.get(taxi.zone_id, 0.0))
        start_loc = RoadLocation(edge_id=taxi.edge_id, offset_m=taxi.offset_m)

        for j, (target_zid, s_idx) in enumerate(zone_slots):
            if target_zid == taxi.zone_id:
                continue
            stop_loc = road_graph.zone_stop_location(target_zid)
            try:
                plan = road_graph.plan_route(
                    start_loc,
                    stop_loc,
                    speed_mps=taxi_speed_mps,
                    blocked_edges=blocked_edges,
                )
            except NoRouteError:
                continue
            if plan.total_distance_m > max_distance_m:
                continue
            eta_s = float(plan.estimated_time_s)
            gamma_eff = gamma_move ** (eta_s / 300.0)
            v_target_eff = float(zone_values.get(target_zid, 0.0)) - crowding_penalty * float(s_idx)
            net_adv = (
                gamma_eff * v_target_eff
                - v_origin
                - move_cost_per_m * float(plan.total_distance_m)
                - value_gate_threshold
            )
            if net_adv <= 0.0:
                continue
            tie = 1e-9 * (i * 100 + j)
            cost_matrix[i, j] = -net_adv + tie
            meta[(i, j)] = ValueRepositionCandidate(
                vehicle_id=taxi.vehicle_id,
                target_zone_id=target_zid,
                eta_s=eta_s,
                distance_m=float(plan.total_distance_m),
                net_value_advantage=float(net_adv),
                pressure_before=float(max(0.0, pressures.get(target_zid, 0.0))),
            )

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    selected: list[ValueRepositionCandidate] = []
    for r, c in zip(row_ind, col_ind, strict=True):
        r_i, c_i = int(r), int(c)
        if c_i < n_slots and (r_i, c_i) in meta:
            selected.append(meta[(r_i, c_i)])

    selected.sort(
        key=lambda item: (
            -item.net_value_advantage,
            -item.pressure_before,
            item.vehicle_id,
            item.target_zone_id,
        )
    )
    return selected[:max_vehicles]


def allocate_selective_incentives(
    candidates: Sequence[ValueRepositionCandidate],
    *,
    incentive_scale: float = 2000.0,
    bonus_max: float = 5000.0,
    remaining_budget: float = 0.0,
    round_budget_cap: float = 10000.0,
    per_vehicle_cap: float = 5000.0,
) -> dict[str, float]:
    """Attach positive bonuses strictly proportional to net_value_advantage within all caps."""
    if (
        remaining_budget <= 0.0
        or round_budget_cap <= 0.0
        or per_vehicle_cap <= 0.0
        or bonus_max <= 0.0
        or incentive_scale <= 0.0
    ):
        return {c.vehicle_id: 0.0 for c in candidates}

    round_avail = min(float(remaining_budget), float(round_budget_cap))
    ordered = sorted(
        candidates,
        key=lambda c: (-c.net_value_advantage, -c.pressure_before, c.vehicle_id),
    )
    allocated: dict[str, float] = {}
    for cand in ordered:
        if cand.net_value_advantage <= 0.0:
            allocated[cand.vehicle_id] = 0.0
            continue
        raw = float(np.clip(incentive_scale * cand.net_value_advantage, 0.0, bonus_max))
        capped = min(raw, float(per_vehicle_cap), round_avail)
        capped = max(0.0, capped)
        allocated[cand.vehicle_id] = capped
        round_avail = max(0.0, round_avail - capped)
    return allocated


class RLValueDispatchPolicy(DispatchPolicy):
    """Policy D: Spatiotemporal Value Network + Exact Bipartite Matching + Value-Gated Repo."""

    def __init__(
        self,
        city_config: CityConfig,
        dispatch_config: Any | None = None,
        *,
        blocked_edges: set[str] | None = None,
        value_network: ZoneValueNetwork | None = None,
        rl_checkpoint_dir: Path | str | None = None,
        exploration_epsilon: float = 0.0,
        device: str = "cpu",
    ) -> None:
        from module4_dispatch.policies import DispatchConfig

        self.city_config = city_config
        self.road_graph = RoadGraph(city_config)
        self.config: DispatchConfig = dispatch_config or DispatchConfig()
        self.blocked_edges = set(blocked_edges or ())
        self.last_supply_estimate: SupplyDemandEstimate | None = None
        self.last_rejected_offers: list[tuple[str, str, float]] = []
        self.last_zone_values: dict[str, float] = {zid: 0.0 for zid in ZONE_IDS}
        self.last_zone_features: dict[str, np.ndarray] = {}
        self.exploration_epsilon = float(exploration_epsilon)
        self.device = torch.device(device)

        if value_network is not None:
            self.value_network = value_network.to(self.device)
            self.value_network.eval()
        elif rl_checkpoint_dir is not None:
            city_hash = compute_city_config_hash(city_config)
            self.value_network, ckpt_meta = load_value_checkpoint(
                rl_checkpoint_dir,
                expected_city_config_hash=city_hash,
                device=device,
            )
            if dispatch_config is None and isinstance(ckpt_meta.get("rl_value_config"), Mapping):
                self.config = self.config.model_copy(
                    update={"rl_value": RLValueConfig.model_validate(ckpt_meta["rl_value_config"])}
                )
        else:
            self.value_network = ZoneValueNetwork().to(self.device)
            self.value_network.eval()

    @property
    def policy_name(self) -> Literal["D_rl_value_dispatch"]:
        return "D_rl_value_dispatch"

    def _compute_zone_values(
        self,
        snapshot: FleetSnapshot,
        waiting_calls: Sequence[CallRecord],
        supply_est: SupplyDemandEstimate,
        pressures: Mapping[str, float],
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        feat_map, feat_mat = extract_zone_features(
            snapshot,
            waiting_calls,
            supply_est,
            pressures,
            total_budget=self.config.incentives.total_budget,
        )
        values = self.value_network.predict_zone_values(feat_mat, device=self.device)
        return values, feat_map

    def decide(
        self,
        snapshot: FleetSnapshot,
        waiting_calls: Sequence[CallRecord],
        forecast: ForecastBatch | None,
        random_context: KeyedRandomContext,
    ) -> PolicyProposal:
        self.last_rejected_offers = []
        rl_cfg = self.config.rl_value

        # 1. Pre-dispatch supply/demand state & zone value estimation
        pre_supply = estimate_supply_and_demand(
            snapshot,
            forecast,
            self.road_graph,
            horizon_s=self.config.supply.horizon_s,
            avg_service_time_s=self.config.supply.avg_service_time_s,
            tick_duration_s=self.city_config.simulation_clock.tick_duration_s,
            assigned_vehicle_ids=None,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )
        pre_pressures = compute_zone_pressure(
            pre_supply.demand_30m,
            pre_supply.capacity_30m,
            smoothing_c=self.config.imbalance.smoothing_c,
        )
        pre_values, pre_features = self._compute_zone_values(
            snapshot, waiting_calls, pre_supply, pre_pressures
        )
        self.last_zone_features = pre_features

        # 2. Exact bipartite order dispatch maximizing pickup_score(i, c)
        match_res = solve_value_bipartite_dispatch(
            snapshot,
            waiting_calls,
            self.road_graph,
            pre_values,
            max_pickup_eta_s=self.config.matching.max_pickup_eta_s,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
            base_reward=rl_cfg.base_reward,
            eta_weight=rl_cfg.eta_weight,
            wait_urgency_weight=rl_cfg.wait_urgency_weight,
            aging_linear_weight=rl_cfg.aging_linear_weight,
            aging_quadratic_weight=rl_cfg.aging_quadratic_weight,
            aging_max_wait_s=rl_cfg.aging_max_wait_s,
            gamma_trip=rl_cfg.gamma_trip,
            value_diff_clip=rl_cfg.value_diff_clip,
        )

        # 3. Post-dispatch supply/demand & zone values for value-gated repositioning
        post_supply = estimate_supply_and_demand(
            snapshot,
            forecast,
            self.road_graph,
            horizon_s=self.config.supply.horizon_s,
            avg_service_time_s=self.config.supply.avg_service_time_s,
            tick_duration_s=self.city_config.simulation_clock.tick_duration_s,
            assigned_vehicle_ids=match_res.assigned_vehicle_ids,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )
        self.last_supply_estimate = post_supply
        pressures = compute_zone_pressure(
            post_supply.demand_30m,
            post_supply.capacity_30m,
            smoothing_c=self.config.imbalance.smoothing_c,
        )
        post_values, _ = self._compute_zone_values(
            snapshot, waiting_calls, post_supply, pressures
        )
        self.last_zone_values = post_values

        # Mild low-demand gate calibration: avoid locking sparse taxis in low-value repositions
        mean_zone_demand = sum(
            max(0.0, float(v)) for v in post_supply.demand_30m.values()
        ) / float(NUM_ZONES)
        low_demand_ratio = 0.0
        if (
            rl_cfg.low_demand_zone_threshold > 0.0
            and mean_zone_demand < rl_cfg.low_demand_zone_threshold
        ):
            low_demand_ratio = float(
                np.clip(
                    (rl_cfg.low_demand_zone_threshold - mean_zone_demand)
                    / rl_cfg.low_demand_zone_threshold,
                    0.0,
                    1.0,
                )
            )
        effective_gate_threshold = (
            rl_cfg.value_gate_threshold + rl_cfg.low_demand_gate_boost * low_demand_ratio
        )
        effective_incentive_scale = rl_cfg.incentive_scale * (1.0 - 0.5 * low_demand_ratio)

        # 4. Value-gated repositioning (remaining idle taxis x {Hold_i} U {Target Zones})
        candidates = plan_value_gated_repositions(
            snapshot,
            self.road_graph,
            post_values,
            pressures,
            exclude_vehicle_ids=match_res.assigned_vehicle_ids,
            gamma_move=rl_cfg.gamma_move,
            move_cost_per_m=rl_cfg.move_cost_per_m,
            value_gate_threshold=effective_gate_threshold,
            crowding_penalty=rl_cfg.crowding_penalty,
            max_distance_m=self.config.reposition.max_reposition_distance_m,
            max_vehicles=self.config.reposition.max_reposition_vehicles_per_round,
            blocked_edges=self.blocked_edges,
            taxi_speed_mps=self.config.matching.taxi_speed_mps,
        )

        # Optional epsilon-greedy exploration strictly during training rollouts
        if self.exploration_epsilon > 0.0:
            candidates = self._apply_exploration(
                snapshot=snapshot,
                candidates=candidates,
                pressures=pressures,
                assigned_ids=match_res.assigned_vehicle_ids,
                random_context=random_context,
            )

        # 5. Selective incentives strictly bounded by budget caps
        allocated = allocate_selective_incentives(
            candidates,
            incentive_scale=effective_incentive_scale,
            bonus_max=self.config.incentives.bonus_max,
            remaining_budget=snapshot.remaining_budget,
            round_budget_cap=self.config.incentives.round_budget_cap,
            per_vehicle_cap=self.config.incentives.per_vehicle_cap,
        )

        # 6. Exact same driver response function & keyed RNG as Policy B and Policy C
        driver_cfg: DriverResponseConfig = self.config.driver_response.to_runtime_config()
        repositions: list[RepositionProposal] = []
        zone_incentives: dict[str, float] = {zid: 0.0 for zid in ZONE_IDS}
        for cand in candidates:
            bonus = allocated.get(cand.vehicle_id, 0.0)
            zone_incentives[cand.target_zone_id] = max(
                zone_incentives[cand.target_zone_id], float(bonus)
            )
            accepted, prob = evaluate_driver_acceptance(
                vehicle_id=cand.vehicle_id,
                decision_tick=snapshot.tick,
                bonus=bonus,
                travel_time_s=cand.eta_s,
                random_context=random_context,
                config=driver_cfg,
            )
            if accepted:
                repositions.append(
                    RepositionProposal(
                        vehicle_id=cand.vehicle_id,
                        target_zone_id=cand.target_zone_id,
                        incentive_amount=float(bonus),
                        pressure_score=float(cand.pressure_before),
                        acceptance_prob=float(prob),
                    )
                )
            else:
                self.last_rejected_offers.append(
                    (cand.vehicle_id, cand.target_zone_id, float(bonus))
                )

        return PolicyProposal(
            policy_name="D_rl_value_dispatch",
            tick=snapshot.tick,
            timestamp=snapshot.timestamp,
            assignments=match_res.assignments,
            repositions=repositions,
            zone_pressure=pressures,
            zone_incentive=zone_incentives,
        )

    def _apply_exploration(
        self,
        *,
        snapshot: FleetSnapshot,
        candidates: list[ValueRepositionCandidate],
        pressures: Mapping[str, float],
        assigned_ids: set[str],
        random_context: KeyedRandomContext,
    ) -> list[ValueRepositionCandidate]:
        max_v = self.config.reposition.max_reposition_vehicles_per_round
        if max_v <= 0:
            return []
        cand_by_vid = {c.vehicle_id: c for c in candidates}
        eligible = sorted(
            [
                v
                for v in snapshot.vehicles
                if v.role == VehicleRole.TAXI
                and v.status == TaxiStatus.IDLE
                and v.assigned_call_id is None
                and v.vehicle_id not in assigned_ids
                and snapshot.tick >= v.cooldown_until_tick
            ],
            key=lambda v: v.vehicle_id,
        )
        for v in eligible:
            if v.vehicle_id in cand_by_vid:
                continue
            gen = random_context.generator_for(
                vehicle_id=v.vehicle_id,
                decision_tick=snapshot.tick,
                event_type="rl_repo_explore",
            )
            if float(gen.random()) >= self.exploration_epsilon:
                continue
            start_loc = RoadLocation(edge_id=v.edge_id, offset_m=v.offset_m)
            reachable: list[ValueRepositionCandidate] = []
            for zid in ZONE_IDS:
                if zid == v.zone_id:
                    continue
                stop_loc = self.road_graph.zone_stop_location(zid)
                try:
                    plan = self.road_graph.plan_route(
                        start_loc,
                        stop_loc,
                        speed_mps=self.config.matching.taxi_speed_mps,
                        blocked_edges=self.blocked_edges,
                    )
                except NoRouteError:
                    continue
                if plan.total_distance_m <= self.config.reposition.max_reposition_distance_m:
                    reachable.append(
                        ValueRepositionCandidate(
                            vehicle_id=v.vehicle_id,
                            target_zone_id=zid,
                            eta_s=float(plan.estimated_time_s),
                            distance_m=float(plan.total_distance_m),
                            net_value_advantage=0.15,
                            pressure_before=float(max(0.0, pressures.get(zid, 0.0))),
                        )
                    )
            if reachable and len(cand_by_vid) < max_v:
                picked = reachable[int(gen.integers(0, len(reachable)))]
                cand_by_vid[v.vehicle_id] = picked
        out = list(cand_by_vid.values())
        out.sort(key=lambda item: (-item.net_value_advantage, item.vehicle_id))
        return out[:max_v]


@dataclass(frozen=True)
class SMDPTransition:
    """Single vehicle SMDP transition tuple (s_origin, reward, s_dest, dt_s, done)."""

    s_origin: np.ndarray
    reward: float
    s_dest: np.ndarray
    dt_s: float
    done: bool
    action_type: str = "hold"


@dataclass
class _PendingVehicleTransition:
    action_type: str  # "trip", "repo", "hold"
    s_origin: np.ndarray
    start_tick: int
    call_id: str | None = None
    start_empty_dist: float = 0.0
    start_repo_dist: float = 0.0
    start_incentive_rev: float = 0.0


def collect_smdp_transitions(
    *,
    city_config: CityConfig,
    scenario: Any,
    master_seed: int,
    dispatch_config: Any,
    value_network: ZoneValueNetwork,
    forecast_provider: ForecastProvider,
    calls: Sequence[CallRecord] | None = None,
    history_builder: Callable[[datetime, TrafficWorld], np.ndarray[Any, np.dtype[np.float32]]]
    | None = None,
    exploration_epsilon: float = 0.15,
) -> tuple[list[SMDPTransition], dict[str, float]]:
    """Run one closed-loop episode with Policy D and collect vehicle SMDP transitions."""
    from module4_dispatch.runner import (
        ScenarioForecastProvider,
        build_history_tensor_from_counts,
        generate_scenario_calls,
    )

    road_graph = RoadGraph(city_config)
    fleet = build_default_fleet(
        road_graph,
        num_taxis=scenario.num_taxis,
        master_seed=master_seed,
    )
    if scenario.speed_scale != 1.0:
        for v in fleet:
            v.max_speed_mps *= scenario.speed_scale

    exogenous_calls = (
        list(calls)
        if calls is not None
        else generate_scenario_calls(city_config, scenario, master_seed=master_seed)
    )
    engine_cfg = EngineConfig(
        pickup_dwell_s=dispatch_config.experiment.pickup_dwell_s,
        dropoff_dwell_s=dispatch_config.experiment.dropoff_dwell_s,
        reposition_cooldown_s=dispatch_config.reposition.cooldown_s,
        allow_dispatch_while_repositioning=dispatch_config.matching.allow_dispatch_while_repositioning,
    )
    world = TrafficWorld(
        city_config=city_config,
        run_id=f"rl_rollout_{scenario.name}_s{master_seed}",
        start_time=scenario.start_time,
        policy_name="D_rl_value_dispatch",
        master_seed=master_seed,
        total_budget=dispatch_config.incentives.total_budget,
        vehicles=fleet,
        obstacles=list(scenario.obstacles),
        calls=exogenous_calls,
        engine_config=engine_cfg,
    )
    blocked = fully_blocked_edges(road_graph, list(scenario.obstacles))
    policy = RLValueDispatchPolicy(
        city_config,
        dispatch_config,
        blocked_edges=blocked,
        value_network=value_network,
        exploration_epsilon=exploration_epsilon,
        device=str(next(value_network.parameters()).device),
    )
    provider: ForecastProvider = forecast_provider or ScenarioForecastProvider(scenario)
    rng_ctx = KeyedRandomContext(master_seed=master_seed)

    dt_s = city_config.simulation_clock.tick_duration_s
    total_ticks = scenario.duration_s // dt_s
    decision_stride = max(1, dispatch_config.experiment.decision_interval_s // dt_s)
    forecast_stride = max(1, dispatch_config.experiment.forecast_interval_s // dt_s)

    bucket_counts = [np.zeros(NUM_ZONES, dtype=np.float32)]
    seen_in_bucket: set[str] = set()
    current_forecast: ForecastBatch | None = None

    pending: dict[str, _PendingVehicleTransition] = {}
    transitions: list[SMDPTransition] = []

    for tick in range(0, total_ticks + 1, decision_stride):
        snap = world.advance_to(tick)
        for cid, pax in world.passengers.items():
            if cid not in seen_in_bucket and pax.requested_tick <= tick:
                seen_in_bucket.add(cid)
                z_idx = ZONE_INDEX[pax.call_record.origin_zone_id]
                bucket_counts[-1][z_idx] += 1.0

        if tick % forecast_stride == 0 or current_forecast is None:
            as_of_dt = world.clock.tick_to_datetime(tick)
            hist_tensor = (
                history_builder(as_of_dt, world)
                if history_builder is not None
                else build_history_tensor_from_counts(bucket_counts)
            )
            current_forecast = provider.predict(as_of_dt, hist_tensor, known_external=None)
            if tick > 0 and tick % forecast_stride == 0:
                bucket_counts.append(np.zeros(NUM_ZONES, dtype=np.float32))

        waiting_now = world.waiting_calls()
        supply_now = estimate_supply_and_demand(
            snap,
            current_forecast,
            road_graph,
            horizon_s=dispatch_config.supply.horizon_s,
            avg_service_time_s=dispatch_config.supply.avg_service_time_s,
            tick_duration_s=dt_s,
            blocked_edges=blocked,
            taxi_speed_mps=dispatch_config.matching.taxi_speed_mps,
        )
        pressures_now = compute_zone_pressure(
            supply_now.demand_30m,
            supply_now.capacity_30m,
            smoothing_c=dispatch_config.imbalance.smoothing_c,
        )
        feat_now, _ = extract_zone_features(
            snap,
            waiting_now,
            supply_now,
            pressures_now,
            total_budget=dispatch_config.incentives.total_budget,
        )
        is_terminal_tick = tick >= total_ticks

        # 1. Close completed / terminal pending transitions before new policy decisions
        for vid, pend in list(pending.items()):
            veh = world.vehicles[vid]
            elapsed_s = float(max(1, tick - pend.start_tick) * dt_s)
            s_dest = feat_now[veh.zone_id]

            if pend.action_type == "trip":
                assert pend.call_id is not None
                pax = world.passengers[pend.call_id]
                if pax.status == PassengerStatus.COMPLETED:
                    reward = (
                        1.0
                        - 0.002 * float(pax.wait_s)
                        - 0.0005 * float(pax.pickup_distance_m or 0.0)
                    )
                    transitions.append(
                        SMDPTransition(
                            s_origin=pend.s_origin,
                            reward=reward,
                            s_dest=s_dest,
                            dt_s=elapsed_s,
                            done=is_terminal_tick,
                            action_type="trip",
                        )
                    )
                    del pending[vid]
                elif pax.status == PassengerStatus.CANCELLED:
                    dist_delta = max(0.0, veh.empty_distance_m - pend.start_empty_dist)
                    transitions.append(
                        SMDPTransition(
                            s_origin=pend.s_origin,
                            reward=-0.0005 * dist_delta,
                            s_dest=s_dest,
                            dt_s=elapsed_s,
                            done=is_terminal_tick,
                            action_type="trip_cancelled",
                        )
                    )
                    del pending[vid]
                elif is_terminal_tick:
                    if pax.status == PassengerStatus.ONBOARD:
                        reward = (
                            0.5
                            - 0.002 * float(pax.wait_s)
                            - 0.0005 * float(pax.pickup_distance_m or 0.0)
                        )
                    else:
                        reward = 0.0
                    transitions.append(
                        SMDPTransition(
                            s_origin=pend.s_origin,
                            reward=reward,
                            s_dest=s_dest,
                            dt_s=elapsed_s,
                            done=True,
                            action_type="trip_partial",
                        )
                    )
                    del pending[vid]

            elif pend.action_type == "repo":
                if veh.status == TaxiStatus.IDLE:
                    repo_dist = max(0.0, veh.reposition_distance_m - pend.start_repo_dist)
                    inc_paid = max(0.0, veh.incentive_revenue - pend.start_incentive_rev)
                    reward = -0.0008 * repo_dist - 0.00015 * inc_paid
                    transitions.append(
                        SMDPTransition(
                            s_origin=pend.s_origin,
                            reward=reward,
                            s_dest=s_dest,
                            dt_s=elapsed_s,
                            done=is_terminal_tick,
                            action_type="repo",
                        )
                    )
                    del pending[vid]
                elif is_terminal_tick:
                    repo_dist = max(0.0, veh.reposition_distance_m - pend.start_repo_dist)
                    transitions.append(
                        SMDPTransition(
                            s_origin=pend.s_origin,
                            reward=-0.0008 * repo_dist,
                            s_dest=s_dest,
                            dt_s=elapsed_s,
                            done=True,
                            action_type="repo_partial",
                        )
                    )
                    del pending[vid]

            elif pend.action_type == "hold":
                transitions.append(
                    SMDPTransition(
                        s_origin=pend.s_origin,
                        reward=0.0,
                        s_dest=s_dest,
                        dt_s=elapsed_s,
                        done=is_terminal_tick,
                        action_type="hold",
                    )
                )
                del pending[vid]

        if is_terminal_tick:
            break

        # 2. Decide & apply policy actions, then open new pending transitions
        proposal = policy.decide(snap, waiting_now, current_forecast, rng_ctx)
        for rej_vid, rej_zone, rej_amt in policy.last_rejected_offers:
            world.record_incentive_offer_rejection(
                vehicle_id=rej_vid,
                target_zone_id=rej_zone,
                amount=rej_amt,
            )
        apply_res = world.apply(proposal)
        world.update_zone_hud_from_proposal(
            proposal=proposal,
            forecast=current_forecast,
            estimated_supply_by_zone=(
                policy.last_supply_estimate.capacity_30m
                if policy.last_supply_estimate is not None
                else None
            ),
        )

        accepted_calls = set(apply_res.accepted_assignments)
        accepted_repos = set(apply_res.accepted_repositions)

        for asgn in proposal.assignments:
            if asgn.call_id in accepted_calls:
                veh = world.vehicles[asgn.vehicle_id]
                pending[asgn.vehicle_id] = _PendingVehicleTransition(
                    action_type="trip",
                    s_origin=feat_now[veh.zone_id].copy(),
                    start_tick=tick,
                    call_id=asgn.call_id,
                    start_empty_dist=veh.empty_distance_m,
                )

        for repo in proposal.repositions:
            if repo.vehicle_id in accepted_repos:
                veh = world.vehicles[repo.vehicle_id]
                pending[repo.vehicle_id] = _PendingVehicleTransition(
                    action_type="repo",
                    s_origin=feat_now[veh.zone_id].copy(),
                    start_tick=tick,
                    start_repo_dist=veh.reposition_distance_m,
                    start_incentive_rev=veh.incentive_revenue,
                )

        for veh in world.vehicles.values():
            if (
                veh.role == VehicleRole.TAXI
                and veh.vehicle_id not in pending
                and veh.status == TaxiStatus.IDLE
            ):
                pending[veh.vehicle_id] = _PendingVehicleTransition(
                    action_type="hold",
                    s_origin=feat_now[veh.zone_id].copy(),
                    start_tick=tick,
                )

    world.mark_succeeded()
    completed = sum(1 for p in world.passengers.values() if p.status == PassengerStatus.COMPLETED)
    stats = {
        "completed_calls": float(completed),
        "total_calls": float(len(world.passengers) + len(world.rejected_calls)),
        "incentive_cost": float(world.spent_budget),
        "num_transitions": float(len(transitions)),
    }
    return transitions, stats


@dataclass
class ReplayBuffer:
    """Bounded FIFO buffer of SMDPTransition tuples."""

    capacity: int = 100_000
    items: list[SMDPTransition] = field(default_factory=list)

    def extend(self, new_items: Sequence[SMDPTransition]) -> None:
        self.items.extend(new_items)
        if len(self.items) > self.capacity:
            self.items = self.items[-self.capacity :]

    def __len__(self) -> int:
        return len(self.items)


def smdp_td_update_epoch(
    *,
    online_net: ZoneValueNetwork,
    target_net: ZoneValueNetwork,
    optimizer: torch.optim.Optimizer,
    transitions: Sequence[SMDPTransition],
    gamma: float = 0.92,
    tau: float = 0.05,
    batch_size: int = 256,
    rng: np.random.Generator | None = None,
    device: torch.device = torch.device("cpu"),
) -> float:
    """Run one SMDP semi-gradient TD(0) epoch with Huber loss and soft target update."""
    if not transitions:
        return 0.0

    n = len(transitions)
    s_orig = torch.from_numpy(
        np.stack([t.s_origin for t in transitions]).astype(np.float32)
    ).to(device)
    s_dest = torch.from_numpy(
        np.stack([t.s_dest for t in transitions]).astype(np.float32)
    ).to(device)
    rewards = torch.tensor([t.reward for t in transitions], dtype=torch.float32, device=device)
    discounts = torch.tensor(
        [0.0 if t.done else (gamma ** (t.dt_s / 300.0)) for t in transitions],
        dtype=torch.float32,
        device=device,
    )

    perm = rng.permutation(n) if rng is not None else np.random.permutation(n)
    online_net.train()
    target_net.eval()

    total_loss = 0.0
    total_samples = 0
    for start in range(0, n, batch_size):
        idx = torch.from_numpy(perm[start : start + batch_size]).long().to(device)
        xb = s_orig[idx]
        xd = s_dest[idx]
        rb = rewards[idx]
        gb = discounts[idx]

        with torch.no_grad():
            v_next = target_net(xd)
            td_target = rb + gb * v_next

        v_pred = online_net(xb)
        loss = torch.nn.functional.smooth_l1_loss(v_pred, td_target)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online_net.parameters(), max_norm=5.0)
        optimizer.step()

        # Soft target network update
        with torch.no_grad():
            for p_tgt, p_on in zip(target_net.parameters(), online_net.parameters(), strict=True):
                p_tgt.data.mul_(1.0 - tau).add_(p_on.data, alpha=tau)

        bs = int(idx.numel())
        total_loss += float(loss.item()) * bs
        total_samples += bs

    online_net.eval()
    return total_loss / max(1, total_samples)
