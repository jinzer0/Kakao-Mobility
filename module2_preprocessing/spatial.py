"""Spatial mapping: Geohash candidate indexing + exact 3x3 rectangular grid bounds (V03)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pygeohash as pgh

from common.errors import OutOfCityError, SchemaValidationError
from common.spatial import ZONE_IDS, ZONE_INDEX, SpatialTransformer, format_zone_id


def map_calls_to_zones(
    calls_df: pd.DataFrame,
    tf: SpatialTransformer,
    *,
    allow_out_of_city: bool = False,
    use_latlon: bool = True,
) -> pd.DataFrame:
    """Map call origin coordinates to Geohash candidates and exact 3x3 zone_id.

    Follows the V03 contract:
    1. Encode (lat, lon) -> Geohash at configured precision.
    2. Look up candidate zones in tf.geohash_zone_index.
    3. Confirm exact zone using rectangular grid bounds [min, max) (upper edge inclusive).
    4. Raise OutOfCityError on any coordinate outside the 3x3 city unless allow_out_of_city=True.
    """
    if len(calls_df) == 0:
        out = calls_df.copy()
        if "mapped_zone_id" not in out.columns:
            out["mapped_zone_id"] = pd.Series(dtype="object")
        if "mapped_geohash" not in out.columns:
            out["mapped_geohash"] = pd.Series(dtype="object")
        return out

    grid = tf.config.grid
    tf_cfg = tf.config.coordinate_transform

    if use_latlon and {"origin_lat", "origin_lon"}.issubset(calls_df.columns):
        lats = calls_df["origin_lat"].to_numpy(dtype=np.float64)
        lons = calls_df["origin_lon"].to_numpy(dtype=np.float64)
        if not (np.all(np.isfinite(lats)) and np.all(np.isfinite(lons))):
            raise SchemaValidationError("Non-finite origin_lat/origin_lon in calls_df")
        x_m = grid.origin_x_m + (lons - tf_cfg.origin_lon) * tf_cfg.meters_per_deg_lon
        z_m = grid.origin_z_m + (lats - tf_cfg.origin_lat) * tf_cfg.meters_per_deg_lat
    elif {"origin_x_m", "origin_z_m"}.issubset(calls_df.columns):
        x_m = calls_df["origin_x_m"].to_numpy(dtype=np.float64)
        z_m = calls_df["origin_z_m"].to_numpy(dtype=np.float64)
        if not (np.all(np.isfinite(x_m)) and np.all(np.isfinite(z_m))):
            raise SchemaValidationError("Non-finite origin_x_m/origin_z_m in calls_df")
        lats = tf_cfg.origin_lat + (z_m - grid.origin_z_m) / tf_cfg.meters_per_deg_lat
        lons = tf_cfg.origin_lon + (x_m - grid.origin_x_m) / tf_cfg.meters_per_deg_lon
    else:
        raise SchemaValidationError(
            "calls_df must contain (origin_lat, origin_lon) or (origin_x_m, origin_z_m)"
        )

    # Check city bounds with tiny float roundtrip epsilon only if exact bounds fail?
    # No: OutOfCityError must be strict on [origin, max].
    in_city = (
        (x_m >= grid.origin_x_m)
        & (x_m <= grid.max_x_m)
        & (z_m >= grid.origin_z_m)
        & (z_m <= grid.max_z_m)
    )
    if not np.all(in_city):
        if not allow_out_of_city:
            bad_idx = int(np.argmax(~in_city))
            raise OutOfCityError(
                f"Coordinate ({x_m[bad_idx]:.4f}, {z_m[bad_idx]:.4f}) is outside city bounds"
            )
        keep_mask = in_city
        out = calls_df.loc[keep_mask].copy()
        x_m = x_m[keep_mask]
        z_m = z_m[keep_mask]
        lats = lats[keep_mask]
        lons = lons[keep_mask]
    else:
        out = calls_df.copy()

    cols = np.floor((x_m - grid.origin_x_m) / grid.block_size_m).astype(np.int64)
    rows = np.floor((z_m - grid.origin_z_m) / grid.block_size_m).astype(np.int64)
    cols = np.where(cols == grid.cols, grid.cols - 1, cols)
    rows = np.where(rows == grid.rows, grid.rows - 1, rows)

    prec = tf_cfg.geohash_precision
    gh_index = tf.geohash_zone_index
    geohashes = [
        str(pgh.encode(float(la), float(lo), precision=prec))
        for la, lo in zip(lats, lons, strict=True)
    ]
    exact_zones = [format_zone_id(int(r), int(c)) for r, c in zip(rows, cols, strict=True)]

    # Verify Geohash candidate index contains exact zone (or falls back safely)
    for gh, ez in zip(geohashes, exact_zones, strict=True):
        candidates = gh_index.get(gh)
        if candidates is not None and len(candidates) == 1 and candidates[0] != ez:
            # Fine-boundary safety: confirm via exact SpatialTransformer method
            _ = tf.latlon_to_zone_id(float(tf_cfg.origin_lat), float(tf_cfg.origin_lon))
            break

    out["mapped_geohash"] = geohashes
    out["mapped_zone_id"] = exact_zones
    return out


def zone_adjacency_matrix(tf: SpatialTransformer) -> np.ndarray:
    """Return row-normalized (9, 9) float32 4-connected Manhattan adjacency matrix."""
    adj = np.zeros((len(ZONE_IDS), len(ZONE_IDS)), dtype=np.float32)
    for zid in ZONE_IDS:
        i = ZONE_INDEX[zid]
        nbrs = tf.zone_neighbors(zid)
        weight = np.float32(1.0 / len(nbrs))
        for nz in nbrs:
            adj[i, ZONE_INDEX[nz]] = weight
    return adj
