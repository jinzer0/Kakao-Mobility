# Demand Prediction Module (`docs/PREDICTION.md`)

## 1. Problem Formulation

At prediction issue time `issued_at = T` (aligned to completed 5-minute intervals), `module3_prediction` maps the preceding 2 hours (`24 × 5m` bins) of city-wide features:
- **Input:** `X` of shape `[B, 24, 120]`, `float32` (`common.features.FEATURE_SCHEMA_HASH`)
- **Output:** `Y_hat` of shape `[B, 6, 9]`, `float32`, non-negative and finite, representing predicted call counts across the 9 zones `(0,0)..(2,2)` for the next 30 minutes (`[T, T+5m), ..., [T+25m, T+30m)`).

## 2. Baselines & Deep Sequence Models

### Baselines (`module3_prediction/baselines.py`)
1. `PersistenceBaseline`: Repeats the latest closed bin's `calls_count` across horizons `1..6`.
2. `LastWeekSameTimeBaseline`: Uses the exact corresponding 5-minute slot 7 days (`2,016` bins) prior for each horizon `1..6`.
3. `HistoricalSeasonalMeanBaseline`: Computes mean demand per `(day_of_week, 5m_slot, zone)` strictly from the **Train** split.

### Neural Forecasters (`module3_prediction/models.py`)
- `LSTMForecaster` and `GRUForecaster`: Layer-normalized input -> multi-layer `nn.LSTM` / `nn.GRU` -> LayerNorm + Linear + GELU + Dropout + Linear head -> `[B, 6, 9]`.
- **Non-negative output activation:** `softplus` (default, smooth non-zero gradient everywhere) or `relu`, compared on validation split during tuning.
- **Loss function:** `SmoothL1Loss` (default), `MSELoss`, or `L1Loss`.
- **Effective input length:** Supports `effective_history_steps` (`12` = 1h vs `24` = 2h) inside the frozen `[B, 24, 120]` tensor boundary for validation-split ablation.

## 3. Training, Equal-Budget Tuning & Evaluation Protocol

- **Validation-Only Model Selection:** Both `tune.py` (equal `n_trials` sampled from the same hyperparameter grid for LSTM and GRU) and `train.py` (`seeds: [42, 123, 456]`, early stopping on `val_loss`) select hyperparameters and model family using **validation MAE/loss only**. Test metrics are computed once for reporting and never used for tuning.
- **Metrics (`common.metrics.compute_forecast_metrics`, `module3_prediction/evaluate.py`)**:
  - `MAE`, `RMSE` across all `[B, 6, 9]` predictions.
  - `WAPE = sum(|y_true - y_pred|) / sum(|y_true|)`; returns `None` (`N/A`) when `sum(|y_true|) == 0`.
  - `MAPE = mean(|y_true - y_pred| / |y_true|)` computed strictly over `y_true > 0`; always reported alongside `n_total`, `n_mape_valid`, `mape_valid_ratio`, `zero_actual_count`, and `zero_actual_ratio`.
  - Breakdowns reported for `overall`, `per_zone`, `per_horizon (h1..h6)`, `per_hour (00..23)`, and `per_event (event_active vs no_event)`, plus SVG figures (`actual_vs_pred_zone_1_1.svg`, `model_comparison_metrics.svg`, `horizon_error_curve.svg`, `zone_error_heatmap.svg`).

## 4. `ForecastProvider` & CPU Inference (`module3_prediction/predict.py`)

`CheckpointForecastProvider.from_checkpoint_dir(ckpt_dir, device="cpu")` loads `checkpoint.pt` (`weights_only=True`) and `preprocessing_state.json`, implementing `common.protocols.ForecastProvider`:
- `predict(as_of, history, known_external=None) -> ForecastBatch`
- Enforces `assert_no_future_leakage` on `known_external` (`available_at <= as_of`).
- Returns `ForecastBatch` (`is_test_fixture=False`) convertible to canonical long-form Parquet via `.to_long_frame()`.

## 5. Server GPU Training & Local CPU Inference Commands

```bash
# Equal-budget LSTM vs GRU hyperparameter tuning (validation only)
PYTHONPATH=. .venv/bin/python -m module3_prediction.tune \
  --preprocessed-dir outputs/w1/full_prep \
  --output-dir outputs/w1/full_tune \
  --config configs/prediction.yaml \
  --device cuda \
  --run-id w1_full_tune

# Multi-seed (>=3 seeds) LSTM & GRU training + baseline evaluation
PYTHONPATH=. .venv/bin/python -m module3_prediction.train \
  --preprocessed-dir outputs/w1/full_prep \
  --output-dir outputs/w1/full_train \
  --config configs/prediction.yaml \
  --model-type both \
  --seeds 42 123 456 \
  --device cuda \
  --run-id w1_full_train

# CPU checkpoint load & inference verification
PYTHONPATH=. .venv/bin/python -m module3_prediction.predict \
  --checkpoint-dir outputs/w1/full_train/checkpoints/<best_model_dir> \
  --preprocessed-dir outputs/w1/full_prep \
  --output-dir outputs/w1/cpu_predict \
  --device cpu
```
