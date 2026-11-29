# Synthetic Dataset & Validation (`data/`)

Deterministic synthetic taxi demand and exogenous context generator for the 3x3 virtual Gangnam digital twin (`configs/city.yaml`).

## Contents

- `generate.py`: Seeded generator producing individual `CallRecord` events (`calls.parquet`), observed/forecast weather (`weather.parquet`), announced/unannounced events (`events.parquet`), traffic congestion (`traffic.parquet`), and bin-level collection status (`bin_observations.parquet`).
- `validate.py`: Verifies grid completeness (18 weeks × 9 zones × 5-min = 36,288 bins / 326,592 zone-time rows), 0-call vs positive bins, spatial bounds & Geohash/lat-lon roundtrip checks, external `available_at` semantics, and deterministic hash reproducibility.
- `samples/`: Small 4-hour sample dataset (`48` bins, `432` zone-time rows, `47` calls, `< 150 KB`) for quick inspection and G1 smoke verification.

## Usage

```bash
# Small smoke dataset (24 hours = 288 bins)
PYTHONPATH=. .venv/bin/python -m data.generate --mode smoke --output-dir outputs/w1/data_smoke --run-id w1_smoke_01

# Full 18-week dataset (36,288 bins, 326,592 zone-time rows)
PYTHONPATH=. .venv/bin/python -m data.generate --mode full --output-dir outputs/w1/data_full --run-id w1_full_01
PYTHONPATH=. .venv/bin/python -m data.validate --data-dir outputs/w1/data_full --expected-bins 36288 --check-determinism-config configs/synthetic_data.yaml

# 1,000,000-call spatial-temporal stress benchmark (V15)
PYTHONPATH=. .venv/bin/python -m data.generate --mode stress --output-dir outputs/w1/stress_1m --run-id w1_stress_01
```
