# Synthetic Dataset & Preprocessing Specification (`docs/DATASET.md`)

## 1. Overview & Scope

`data/` and `module2_preprocessing/` generate and transform synthetic taxi demand and external context data for the 3×3 virtual Gangnam digital twin (`configs/city.yaml`).

> **Scope Disclosure:** All call events, weather observations/forecasts, traffic congestion indices, and public/sudden events are synthetically generated from deterministic seeded stochastic processes (`configs/synthetic_data.yaml`). They model realistic spatiotemporal patterns (diurnal curves, weekday/weekend shifts, holidays, rain uplift, announced/unannounced events, neighbor zone spillover, and AR(1) autocorrelation) for controlled digital-twin experiments and **must not** be interpreted as empirical measurements of real Seoul/Gangnam taxi operations.

## 2. Dataset Scales & Files

| Mode | Duration | 5-Min Bins | Zone-Time Rows (`× 9`) | Purpose |
|---|---|---:|---:|---|
| `sample` | 4 hours | 48 | 432 | Committed small sample (`data/samples/`, `< 150 KB`) |
| `smoke` | 24 hours | 288 | 2,592 | Fast local CPU / G1 smoke verification |
| `full` | 18 weeks | 36,288 | 326,592 | Full training/validation/test benchmark |
| `stress` | 18-week span | 36,288 | 326,592 | 1,000,000-call throughput & RSS benchmark (V15) |

Generated tables per dataset directory:
- `calls.parquet`: Individual call requests strictly matching `common.protocols.CallRecord` (`call_id`, `requested_at`, `origin_*`, `dest_*`, `max_wait_s=600`, `is_synthetic=True`, `is_test_fixture=False`, `seed`).
- `weather.parquet`: Observed weather (`record_type="observed"`, `available_at = valid_at + 300s`, ~1.5% simulated sensor dropout) and noisy weather forecasts (`record_type="forecast"`).
- `events.parquet`: Zone-level events split into `announced` (`available_at = event_start - 24h`) and `unannounced` (`available_at = event_start`).
- `traffic.parquet`: City-wide 5-min congestion index (`available_at = timestamp + 300s`, ~1.2% missingness).
- `bin_observations.parquet`: Telemetry flag distinguishing genuine **0-call bins** (`observed_calls=0, calls_missing=False`) from **collection outages** (`calls_missing=True`).

## 3. Spatial Mapping (`module2_preprocessing/spatial.py`)

- Coordinates use Unity meters (`x_m, z_m` in `[0, 300] × [0, 300]`) and virtual WGS-84 `(lat, lon)` via `common.spatial.SpatialTransformer` (roundtrip tolerance `<= 0.001 m`).
- Geohash precision `7` indexes candidate zones (`tf.geohash_zone_index`), followed by exact rectangular grid boundary confirmation `[min, max)` (upper max edge inclusive). Out-of-city coordinates raise `OutOfCityError` unless explicitly filtered (`allow_out_of_city=True`).

## 4. Causal Preprocessing, Splits & Leakage Guards

- **Temporal Grid (`temporal.py`)**: Complete 5-min `[bin_start, bin_end)` axis in `Asia/Seoul`. Calls are excluded if `requested_at >= as_of`.
- **External Joins (`external.py`)**: Strictly enforces `available_at <= cutoff`. Missing values are marked via explicit `*_missing` flags and imputed **backward-in-time only** (`ffill` + train-only median fallback), never `bfill`.
- **Feature Tensor (`features.py`)**: Exact `[B, 24, 120]` `float32` schema (`feature_schema_hash=6e02e95866325edae13dcb6df0b887af5768a5210b5e19e8eb017829250b5c74`):
  - Per zone (9 zones × 12): `calls_count`, `calls_missing`, `calls_lag_{1,3,6,12,288,2016}`, `calls_ma_{6,12}` (strictly excluding target horizon), `neighbor_calls_mean` (4-connected Manhattan neighbors), `event_intensity`.
  - Global (12): `hour_{sin,cos}`, `dow_{sin,cos}`, `is_weekend`, `is_holiday`, `temp_c`, `precip_mm`, `weather_missing`, `traffic_congestion_idx`, `traffic_missing`, `event_missing`.
- **Chronological Splits (`splits.py`)**: 12 weeks Train (`bins 0..24191`) / 3 weeks Val (`24192..30239`) / 3 weeks Test (`30240..36287`). Any anchor whose 30-min target `[idx+1..idx+6]` crosses a split boundary (`10` boundary anchors total) is strictly excluded. `PreprocessingState` (`scaler_version=standard_v1_train_only`) fits mean/std/medians on the Train split only.

## 5. Reproduction Commands

```bash
# 1. Generate & validate full 18-week dataset
PYTHONPATH=. .venv/bin/python -m data.generate --mode full --output-dir outputs/w1/full_data --run-id w1_full_data
PYTHONPATH=. .venv/bin/python -m data.validate --data-dir outputs/w1/full_data --expected-bins 36288 --check-determinism-config configs/synthetic_data.yaml

# 2. Preprocess into [B, 24, 120] train/val/test tensors
PYTHONPATH=. .venv/bin/python -m module2_preprocessing.pipeline --data-dir outputs/w1/full_data --output-dir outputs/w1/full_prep --run-id w1_full_prep

# 3. Run 1,000,000-call stress benchmark (V15)
PYTHONPATH=. .venv/bin/python -m data.generate --mode stress --output-dir outputs/w1/stress_1m --run-id w1_stress_1m
```
