"""Demand prediction models, baselines, training, tuning, evaluation, and CPU inference (W1)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BaselineForecastProvider",
    "CheckpointForecastProvider",
    "DemandSequenceDataset",
    "GRUForecaster",
    "HistoricalSeasonalMeanBaseline",
    "LSTMForecaster",
    "LastWeekSameTimeBaseline",
    "PersistenceBaseline",
    "build_model",
]


def __getattr__(name: str) -> Any:
    if name in {"DemandSequenceDataset"}:
        from module3_prediction import dataset

        return getattr(dataset, name)
    if name in {"GRUForecaster", "LSTMForecaster", "build_model"}:
        from module3_prediction import models

        return getattr(models, name)
    if name in {
        "BaselineForecastProvider",
        "HistoricalSeasonalMeanBaseline",
        "LastWeekSameTimeBaseline",
        "PersistenceBaseline",
    }:
        from module3_prediction import baselines

        return getattr(baselines, name)
    if name in {"CheckpointForecastProvider"}:
        from module3_prediction import predict

        return getattr(predict, name)
    raise AttributeError(f"module 'module3_prediction' has no attribute {name!r}")
