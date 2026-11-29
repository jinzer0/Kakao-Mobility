"""Forecast evaluation (V07): overall, per-zone, per-hour, per-horizon, per-event + plots."""

from __future__ import annotations

import argparse
import html
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from common.errors import SchemaValidationError
from common.features import FORECAST_HORIZON_STEPS, NUM_ZONES
from common.ids_time import parse_kst_timestamp
from common.metrics import ForecastMetrics, compute_forecast_metrics
from common.spatial import ZONE_IDS
from common.storage import atomic_write_text, read_json, read_parquet, write_json


def _metrics_to_dict(m: ForecastMetrics) -> dict[str, Any]:
    return asdict(m)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    issued_at: Sequence[str] | None = None,
    event_active_mask: np.ndarray | None = None,
    timezone: str = "Asia/Seoul",
) -> dict[str, Any]:
    """Compute overall, per-zone, per-horizon, per-hour, and per-event metrics (V07)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or yt.ndim != 3 or yt.shape[1:] != (FORECAST_HORIZON_STEPS, NUM_ZONES):
        raise SchemaValidationError(
            f"Expected [B, {FORECAST_HORIZON_STEPS}, {NUM_ZONES}] arrays, "
            f"got {yt.shape} vs {yp.shape}"
        )

    overall = _metrics_to_dict(compute_forecast_metrics(yt, yp))

    per_zone: dict[str, dict[str, Any]] = {}
    for z_idx, zid in enumerate(ZONE_IDS):
        per_zone[zid] = _metrics_to_dict(compute_forecast_metrics(yt[:, :, z_idx], yp[:, :, z_idx]))

    per_horizon: dict[str, dict[str, Any]] = {}
    for h_idx in range(FORECAST_HORIZON_STEPS):
        per_horizon[f"h{h_idx + 1}"] = _metrics_to_dict(
            compute_forecast_metrics(yt[:, h_idx, :], yp[:, h_idx, :])
        )

    per_hour: dict[str, dict[str, Any]] = {}
    if issued_at is not None and len(issued_at) == len(yt):
        tz = ZoneInfo(timezone)
        hours = np.array(
            [parse_kst_timestamp(ts).astimezone(tz).hour for ts in issued_at],
            dtype=np.int64,
        )
        for hr in range(24):
            mask = hours == hr
            if np.any(mask):
                per_hour[f"{hr:02d}"] = _metrics_to_dict(
                    compute_forecast_metrics(yt[mask], yp[mask])
                )

    per_event: dict[str, dict[str, Any]] = {}
    if event_active_mask is not None and len(event_active_mask) == len(yt):
        ev_mask = np.asarray(event_active_mask, dtype=bool)
        if np.any(ev_mask):
            per_event["event_active"] = _metrics_to_dict(
                compute_forecast_metrics(yt[ev_mask], yp[ev_mask])
            )
        if np.any(~ev_mask):
            per_event["no_event"] = _metrics_to_dict(
                compute_forecast_metrics(yt[~ev_mask], yp[~ev_mask])
            )

    return {
        "overall": overall,
        "per_zone": per_zone,
        "per_horizon": per_horizon,
        "per_hour": per_hour,
        "per_event": per_event,
        "mape_definition": (
            "mean(|y_true - y_pred| / |y_true|) over y_true > 0; None when n_mape_valid == 0"
        ),
        "wape_definition": "sum(|y_true - y_pred|) / sum(|y_true|); None when sum(|y_true|) == 0",
    }


def _svg_line_chart(
    title: str,
    x_labels: list[str],
    series: dict[str, list[float]],
    y_label: str,
    width: int = 860,
    height: int = 360,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 64, 24, 48, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    all_vals = [v for vals in series.values() for v in vals if math.isfinite(v)]
    y_max = max(all_vals) * 1.12 if all_vals and max(all_vals) > 0 else 1.0
    y_min = 0.0
    n_pts = max(len(x_labels), 2)

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
    svg_hdr = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    y_mid = pad_t + plot_h // 2
    parts: list[str] = [
        svg_hdr,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="26" font-family="sans-serif" font-size="16" '
        f'font-weight="bold" fill="#111">{html.escape(title)}</text>',
        f'<text x="16" y="{y_mid}" font-family="sans-serif" font-size="12" fill="#333" '
        f'transform="rotate(-90 16 {y_mid})">{html.escape(y_label)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#444" stroke-width="1.2"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
        f'y2="{pad_t + plot_h}" stroke="#444" stroke-width="1.2"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = y_min + frac * (y_max - y_min)
        yp = pad_t + plot_h - frac * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + plot_w}" y2="{yp:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#555">{yv:.2f}</text>'
        )

    tick_step = max(1, len(x_labels) // 8)
    for idx in range(0, len(x_labels), tick_step):
        xp = pad_l + (idx / max(n_pts - 1, 1)) * plot_w
        parts.append(
            f'<text x="{xp:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="#555">'
            f"{html.escape(x_labels[idx])}</text>"
        )

    legend_x = pad_l + 10
    for s_idx, (name, vals) in enumerate(series.items()):
        color = colors[s_idx % len(colors)]
        pts = []
        for i, v in enumerate(vals):
            xp = pad_l + (i / max(len(vals) - 1, 1)) * plot_w
            yp = pad_t + plot_h - ((v - y_min) / max(y_max - y_min, 1e-9)) * plot_h
            pts.append(f"{xp:.1f},{yp:.1f}")
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts)}"/>'
        )
        lx = legend_x + s_idx * 155
        parts.append(f'<rect x="{lx}" y="{height - 20}" width="12" height="4" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 16}" y="{height - 15}" font-family="sans-serif" '
            f'font-size="11" fill="#222">{html.escape(name)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bar_chart(
    title: str,
    categories: list[str],
    metrics_series: dict[str, list[float]],
    width: int = 860,
    height: int = 360,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 64, 24, 48, 64
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    all_vals = [v for vals in metrics_series.values() for v in vals if math.isfinite(v)]
    y_max = max(all_vals) * 1.15 if all_vals and max(all_vals) > 0 else 1.0
    colors = ["#2563eb", "#dc2626", "#16a34a"]

    n_cats = max(len(categories), 1)
    n_series = max(len(metrics_series), 1)
    group_w = plot_w / n_cats
    bar_w = max(8.0, (group_w * 0.72) / n_series)

    svg_hdr = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    parts: list[str] = [
        svg_hdr,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="26" font-family="sans-serif" font-size="16" '
        f'font-weight="bold" fill="#111">{html.escape(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#444" stroke-width="1.2"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
        f'y2="{pad_t + plot_h}" stroke="#444" stroke-width="1.2"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = frac * y_max
        yp = pad_t + plot_h - frac * plot_h
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + plot_w}" y2="{yp:.1f}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#555">{yv:.2f}</text>'
        )

    for c_idx, cat in enumerate(categories):
        gx = pad_l + c_idx * group_w + group_w * 0.14
        for s_idx, vals in enumerate(metrics_series.values()):
            v = vals[c_idx]
            bh = (v / max(y_max, 1e-9)) * plot_h
            bx = gx + s_idx * bar_w
            by = pad_t + plot_h - bh
            color = colors[s_idx % len(colors)]
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" '
                f'height="{bh:.1f}" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{bx + (bar_w - 2) / 2:.1f}" y="{by - 4:.1f}" '
                f'text-anchor="middle" font-family="sans-serif" font-size="9" '
                f'fill="#333">{v:.2f}</text>'
            )
        cx = pad_l + (c_idx + 0.5) * group_w
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="11" fill="#222">{html.escape(cat)}</text>'
        )

    for s_idx, sname in enumerate(metrics_series.keys()):
        lx = pad_l + s_idx * 140
        color = colors[s_idx % len(colors)]
        parts.append(f'<rect x="{lx}" y="{height - 22}" width="12" height="10" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 16}" y="{height - 13}" font-family="sans-serif" '
            f'font-size="11" fill="#222">{html.escape(sname)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_zone_grid_heatmap(
    title: str,
    zone_maes: dict[str, float],
    width: int = 440,
    height: int = 400,
) -> str:
    pad_l, pad_t = 60, 56
    cell = 96
    vals = list(zone_maes.values())
    vmin, vmax = (min(vals), max(vals)) if vals else (0.0, 1.0)
    span = max(vmax - vmin, 1e-6)
    svg_hdr = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    )
    parts: list[str] = [
        svg_hdr,
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="30" font-family="sans-serif" font-size="15" '
        f'font-weight="bold" fill="#111">{html.escape(title)}</text>',
    ]
    for r in range(3):
        for c in range(3):
            zid = f"({r},{c})"
            v = float(zone_maes.get(zid, 0.0))
            norm = (v - vmin) / span
            red = int(220 - 150 * (1.0 - norm))
            green = int(235 - 140 * norm)
            blue = int(245 - 150 * norm)
            x = pad_l + c * cell
            # Row 2 is north (top), row 0 is south (bottom)
            y = pad_t + (2 - r) * cell
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell - 4}" height="{cell - 4}" '
                f'fill="rgb({red},{green},{blue})" stroke="#333" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{x + (cell - 4) / 2:.1f}" y="{y + 38}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12" font-weight="bold" fill="#111">'
                f"{zid}</text>"
            )
            parts.append(
                f'<text x="{x + (cell - 4) / 2:.1f}" y="{y + 58}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="12" fill="#111">{v:.3f}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def generate_evaluation_plots(
    figures_dir: Path | str,
    *,
    y_true: np.ndarray,
    model_preds: dict[str, np.ndarray],
    model_evals: dict[str, dict[str, Any]],
    best_model_name: str,
    issued_at: Sequence[str] | None = None,
    timezone: str = "Asia/Seoul",
) -> dict[str, str]:
    """Write SVG evaluation plots (and optional PNG if matplotlib is installed)."""
    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, str] = {}

    # 1. Actual vs Predicted in hub zone (1,1) for horizon h=1 over up to 144 points
    z_idx = ZONE_IDS.index("(1,1)")
    n_plot = min(144, len(y_true))
    tz = ZoneInfo(timezone)
    x_labels = (
        [
            parse_kst_timestamp(ts).astimezone(tz).strftime("%m-%d %H:%M")
            for ts in issued_at[:n_plot]
        ]
        if issued_at is not None and len(issued_at) >= n_plot
        else [str(i) for i in range(n_plot)]
    )
    ts_series: dict[str, list[float]] = {
        "Actual (1,1)": y_true[:n_plot, 0, z_idx].astype(float).tolist()
    }
    for name, preds in model_preds.items():
        ts_series[name] = preds[:n_plot, 0, z_idx].astype(float).tolist()
    p1 = atomic_write_text(
        fdir / "actual_vs_pred_zone_1_1.svg",
        _svg_line_chart(
            "Actual vs Predicted (Zone (1,1), Horizon +5m)", x_labels, ts_series, "Calls / 5-min"
        ),
    )
    generated["actual_vs_pred_zone_1_1"] = str(p1)

    # 2. Model comparison bar chart (MAE, RMSE, WAPE)
    cats = list(model_evals.keys())
    bar_series = {
        "MAE": [float(model_evals[m]["overall"]["mae"]) for m in cats],
        "RMSE": [float(model_evals[m]["overall"]["rmse"]) for m in cats],
        "WAPE": [float(model_evals[m]["overall"]["wape"] or 0.0) for m in cats],
    }
    p2 = atomic_write_text(
        fdir / "model_comparison_metrics.svg",
        _svg_bar_chart("Model Comparison (MAE, RMSE, WAPE)", cats, bar_series),
    )
    generated["model_comparison_metrics"] = str(p2)

    # 3. Horizon error curve (h1..h6)
    h_labels = [f"+{5 * (h + 1)}m" for h in range(FORECAST_HORIZON_STEPS)]
    h_series: dict[str, list[float]] = {}
    for m in cats:
        h_series[f"{m} MAE"] = [
            float(model_evals[m]["per_horizon"][f"h{h + 1}"]["mae"])
            for h in range(FORECAST_HORIZON_STEPS)
        ]
    p3 = atomic_write_text(
        fdir / "horizon_error_curve.svg",
        _svg_line_chart("MAE Across 30-Min Forecast Horizons", h_labels, h_series, "MAE"),
    )
    generated["horizon_error_curve"] = str(p3)

    # 4. Zone MAE heatmap for best model
    zone_maes = {
        zid: float(model_evals[best_model_name]["per_zone"][zid]["mae"]) for zid in ZONE_IDS
    }
    p4 = atomic_write_text(
        fdir / "zone_error_heatmap.svg",
        _svg_zone_grid_heatmap(f"3x3 Zone MAE ({best_model_name})", zone_maes),
    )
    generated["zone_error_heatmap"] = str(p4)
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate saved long-form forecast Parquet predictions."
    )
    parser.add_argument("--predictions-parquet", required=True)
    parser.add_argument("--preprocessed-dir", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args(argv)

    from module3_prediction.dataset import extract_event_active_mask, load_preprocessed_splits

    splits = load_preprocessed_splits(args.preprocessed_dir)
    y_true = splits.y_val if args.split == "val" else splits.y_test
    x_arr = splits.X_val if args.split == "val" else splits.X_test
    issued_at = splits.issued_at_val if args.split == "val" else splits.issued_at_test

    pred_df = read_parquet(args.predictions_parquet)
    # Reassemble [B, 6, 9] from canonical long-form Parquet
    zone_map = {zid: idx for idx, zid in enumerate(ZONE_IDS)}
    issued_map = {ts: idx for idx, ts in enumerate(issued_at)}
    y_pred = np.zeros_like(y_true)
    for row in pred_df.itertuples(index=False):
        b = issued_map[str(row.issued_at)]
        h = int(row.horizon_step) - 1
        z = zone_map[str(row.zone_id)]
        y_pred[b, h, z] = float(row.predicted_calls)

    ev_mask = extract_event_active_mask(x_arr, splits.state)
    report = evaluate_predictions(y_true, y_pred, issued_at=issued_at, event_active_mask=ev_mask)
    write_json(args.output_json, report)
    print(read_json(args.output_json)["overall"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
