"""Tests for Module 3 models, baselines, training, tuning, evaluation, and CPU inference."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch

from common.errors import FutureLeakageError
from common.ids_time import ASIA_SEOUL, format_kst_timestamp
from common.protocols import ForecastProvider
from common.storage import read_parquet, read_yaml
from data.generate import generate_dataset, load_synthetic_config
from module2_preprocessing.pipeline import run_preprocessing_pipeline
from module3_prediction.baselines import (
    BaselineForecastProvider,
    HistoricalSeasonalMeanBaseline,
    LastWeekSameTimeBaseline,
    PersistenceBaseline,
)
from module3_prediction.dataset import load_preprocessed_splits
from module3_prediction.evaluate import evaluate_predictions, generate_evaluation_plots
from module3_prediction.models import GRUForecaster, LSTMForecaster
from module3_prediction.predict import CheckpointForecastProvider
from module3_prediction.train import run_training_suite
from module3_prediction.tune import run_tuning


def test_lstm_and_gru_forward_backward_nonnegative() -> None:
    x = torch.randn(4, 24, 120, dtype=torch.float32)
    y = torch.rand(4, 6, 9, dtype=torch.float32) * 3.0

    for cls in (LSTMForecaster, GRUForecaster):
        for act in ("softplus", "relu"):
            model = cls(
                hidden_dim=32,
                num_layers=2,
                dropout=0.1,
                output_activation=act,
                effective_history_steps=12,
            )
            out = model(x)
            assert out.shape == (4, 6, 9)
            assert torch.all(torch.isfinite(out))
            assert torch.all(out >= 0.0)
            loss = torch.nn.functional.smooth_l1_loss(out, y)
            loss.backward()
            for p in model.parameters():
                if p.requires_grad:
                    assert p.grad is not None
                    assert torch.all(torch.isfinite(p.grad))


def test_end_to_end_smoke_train_tune_evaluate_and_cpu_predict(tmp_path: Path) -> None:
    synth_cfg = load_synthetic_config("configs/synthetic_data.yaml")
    bundle = generate_dataset(synth_cfg, seed=20260501, mode="smoke")
    data_dir = tmp_path / "data"
    from data.generate import save_dataset_bundle

    save_dataset_bundle(bundle, data_dir, run_id="test_pred_data")
    prep_dir = tmp_path / "prep"
    run_preprocessing_pipeline(data_dir, prep_dir, run_id="test_pred_prep")

    splits = load_preprocessed_splits(prep_dir)

    # Baselines check
    pers = PersistenceBaseline(splits.state)
    lw = LastWeekSameTimeBaseline(splits.state)
    seas = HistoricalSeasonalMeanBaseline.fit_on_train(splits.y_train, splits.issued_at_train)
    for b in (pers, lw, seas):
        arr = b.predict_batch_array(splits.X_test, issued_at=splits.issued_at_test)
        assert arr.shape == splits.y_test.shape
        assert np.all(np.isfinite(arr)) and np.all(arr >= 0.0)
        provider = BaselineForecastProvider(b)
        assert isinstance(provider, ForecastProvider)

    # Multi-seed (>=3 seeds) training suite for both LSTM & GRU
    train_dir = tmp_path / "train"
    summary = run_training_suite(
        prep_dir,
        train_dir,
        model_types=("lstm", "gru"),
        seeds=(42, 123, 456),
        device_str="cpu",
        run_id="test_pred_train",
        overrides={
            "model": {"hidden_dim": 24, "num_layers": 1, "dropout": 0.1},
            "training": {"max_epochs": 2, "batch_size": 32},
        },
    )
    assert summary["selected_model_family"] in {"lstm", "gru"}
    assert (train_dir / "_SUCCEEDED").exists()
    assert summary["models"]["lstm"]["val"]["n_seeds"] == 3
    assert summary["models"]["gru"]["val"]["n_seeds"] == 3
    for fig_path in summary["figures"].values():
        assert Path(fig_path).exists()

    # Verify CPU loading & ForecastProvider conformance + future leakage guard
    best_ckpt = Path(summary["best_checkpoint_dir"])
    cpu_provider = CheckpointForecastProvider.from_checkpoint_dir(best_ckpt, device="cpu")
    assert isinstance(cpu_provider, ForecastProvider)

    as_of = datetime(2026, 1, 5, 22, 0, tzinfo=ASIA_SEOUL)
    fc = cpu_provider.predict(as_of, splits.X_test[:2])
    arr = fc.to_numpy()
    assert arr.shape == (2, 6, 9)
    assert np.all(np.isfinite(arr)) and np.all(arr >= 0.0)
    assert fc.is_test_fixture is False
    long_df = fc.to_long_frame()
    assert len(long_df) == 2 * 54

    # Saved Parquet predictions from training match ForecastBatch long schema
    saved_pq = read_parquet(best_ckpt / "predictions_test.parquet")
    assert len(saved_pq) == len(splits.X_test) * 54

    # Future leakage in known_external must be rejected
    with pytest.raises(FutureLeakageError):
        cpu_provider.predict(
            as_of,
            splits.X_test[:1],
            known_external={
                "available_timestamps": [format_kst_timestamp(as_of + timedelta(seconds=1))]
            },
        )

    # Equal-budget tuning test (2 trials each)
    tune_dir = tmp_path / "tune"
    tune_res = run_tuning(
        prep_dir,
        tune_dir,
        device_str="cpu",
        seed=42,
        n_trials=2,
        max_epochs_per_trial=2,
        run_id="test_pred_tune",
    )
    assert tune_res["equal_budget_trials_per_model"] == 2
    assert len(tune_res["trials"]["lstm"]) == 2
    assert len(tune_res["trials"]["gru"]) == 2
    assert (tune_dir / "_SUCCEEDED").exists()


def test_evaluation_zero_actual_and_denominator_zero_handling(tmp_path: Path) -> None:
    y_true = np.zeros((2, 6, 9), dtype=np.float32)
    y_pred = np.full((2, 6, 9), 0.5, dtype=np.float32)
    ev = evaluate_predictions(
        y_true,
        y_pred,
        issued_at=["2026-01-05T10:00:00+09:00", "2026-01-05T11:00:00+09:00"],
        event_active_mask=np.array([True, False]),
    )
    assert ev["overall"]["mae"] == pytest.approx(0.5)
    assert ev["overall"]["rmse"] == pytest.approx(0.5)
    assert ev["overall"]["wape"] is None
    assert ev["overall"]["mape"] is None
    assert ev["overall"]["n_total"] == 108
    assert ev["overall"]["n_mape_valid"] == 0
    assert ev["overall"]["zero_actual_ratio"] == pytest.approx(1.0)
    assert "h1" in ev["per_horizon"] and "h6" in ev["per_horizon"]
    assert "10" in ev["per_hour"] and "11" in ev["per_hour"]
    assert "event_active" in ev["per_event"] and "no_event" in ev["per_event"]

    figs = generate_evaluation_plots(
        tmp_path / "figs",
        y_true=y_true,
        model_preds={"test_model": y_pred},
        model_evals={"test_model": ev},
        best_model_name="test_model",
        issued_at=["2026-01-05T10:00:00+09:00", "2026-01-05T11:00:00+09:00"],
    )
    assert len(figs) == 4
    for p in figs.values():
        assert Path(p).exists()
        assert "<svg" in Path(p).read_text(encoding="utf-8")


def test_prediction_config_has_required_three_seeds() -> None:
    cfg = read_yaml("configs/prediction.yaml")
    assert len(cfg["seeds"]) >= 3
