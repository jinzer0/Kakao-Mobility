"""Baseline demand models: persistence, same-time last week, and historical seasonal mean."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from common.features import (
    FEATURE_SCHEMA_HASH,
    FORECAST_HORIZON_STEPS,
    NUM_ZONES,
    validate_feature_tensor,
)
from common.ids_time import format_kst_timestamp, parse_kst_timestamp
from common.protocols import ForecastBatch, assert_no_future_leakage
from common.spatial import ZONE_IDS
from module2_preprocessing.pipeline import PreprocessingState
from module3_prediction.dataset import extract_unscaled_zone_feature


class _BaseBaseline:
    model_version: str = "baseline_v1"

    def predict_batch_array(
        self,
        history: np.ndarray,
        *,
        issued_at: Sequence[str] | None = None,
    ) -> np.ndarray:
        raise NotImplementedError


class PersistenceBaseline(_BaseBaseline):
    """Repeats the latest observed 5-min bin demand across all 6 future steps."""

    model_version = "baseline_persistence_v1"

    def __init__(self, state: PreprocessingState) -> None:
        self.state = state

    def predict_batch_array(
        self,
        history: np.ndarray,
        *,
        issued_at: Sequence[str] | None = None,
    ) -> np.ndarray:
        _ = issued_at
        validate_feature_tensor(history)
        last_counts = extract_unscaled_zone_feature(
            history, self.state, feature_base="calls_count", step_idx=-1
        )  # [B, 9]
        preds = np.repeat(last_counts[:, None, :], FORECAST_HORIZON_STEPS, axis=1)
        out: np.ndarray = np.maximum(preds, 0.0).astype(np.float32)
        return out


class LastWeekSameTimeBaseline(_BaseBaseline):
    """Predicts each future horizon step using the exact same slot 7 days (2016 bins) earlier."""

    model_version = "baseline_last_week_v1"

    def __init__(
        self,
        state: PreprocessingState,
        *,
        historical_targets_by_bin_start: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self.state = state
        self._lookup = dict(historical_targets_by_bin_start or {})

    def predict_batch_array(
        self,
        history: np.ndarray,
        *,
        issued_at: Sequence[str] | None = None,
    ) -> np.ndarray:
        validate_feature_tensor(history)
        batch_size = history.shape[0]
        if issued_at is not None and self._lookup:
            if len(issued_at) != batch_size:
                raise ValueError("issued_at length must match batch size")
            out = np.empty((batch_size, FORECAST_HORIZON_STEPS, NUM_ZONES), dtype=np.float32)
            fallback = extract_unscaled_zone_feature(
                history, self.state, feature_base="calls_lag_2016", step_idx=-1
            )
            for b_idx, ts_str in enumerate(issued_at):
                issued_dt = parse_kst_timestamp(ts_str)
                for h in range(FORECAST_HORIZON_STEPS):
                    past_target_start = (
                        issued_dt + timedelta(seconds=h * self.state.step_s) - timedelta(days=7)
                    )
                    key = format_kst_timestamp(past_target_start)
                    if key in self._lookup:
                        out[b_idx, h] = self._lookup[key]
                    else:
                        out[b_idx, h] = fallback[b_idx]
            return np.maximum(out, 0.0).astype(np.float32)

        # Fallback when invoked purely from [B, 24, 120] without historical lookup table
        lag_2016 = extract_unscaled_zone_feature(
            history, self.state, feature_base="calls_lag_2016", step_idx=-1
        )
        preds = np.repeat(lag_2016[:, None, :], FORECAST_HORIZON_STEPS, axis=1)
        fallback_out: np.ndarray = np.maximum(preds, 0.0).astype(np.float32)
        return fallback_out


class HistoricalSeasonalMeanBaseline(_BaseBaseline):
    """Mean demand per (day_of_week, 5-min slot_of_day, zone) estimated on TRAIN ONLY."""

    model_version = "baseline_seasonal_mean_v1"

    def __init__(
        self,
        *,
        slot_means: np.ndarray,  # [7, slots_per_day, 9]
        global_zone_means: np.ndarray,  # [9]
        step_s: int = 300,
        timezone: str = "Asia/Seoul",
    ) -> None:
        self.slot_means = slot_means.astype(np.float32)
        self.global_zone_means = global_zone_means.astype(np.float32)
        self.step_s = step_s
        self.slots_per_day = slot_means.shape[1]
        self.timezone = timezone

    @classmethod
    def fit_on_train(
        cls,
        y_train: np.ndarray,
        issued_at_train: Sequence[str],
        *,
        step_s: int = 300,
        timezone: str = "Asia/Seoul",
    ) -> HistoricalSeasonalMeanBaseline:
        """Fit seasonal lookup table strictly on the training split."""
        tz = ZoneInfo(timezone)
        slots_per_day = 86400 // step_s
        sums = np.zeros((7, slots_per_day, NUM_ZONES), dtype=np.float64)
        counts = np.zeros((7, slots_per_day), dtype=np.int64)
        for b_idx, ts_str in enumerate(issued_at_train):
            issued_dt = parse_kst_timestamp(ts_str)
            for h in range(FORECAST_HORIZON_STEPS):
                target_start = (issued_dt + timedelta(seconds=h * step_s)).astimezone(tz)
                dow = target_start.weekday()
                sec_in_day = (
                    target_start.hour * 3600 + target_start.minute * 60 + target_start.second
                )
                slot = (sec_in_day // step_s) % slots_per_day
                sums[dow, slot] += y_train[b_idx, h]
                counts[dow, slot] += 1

        global_means = np.mean(y_train, axis=(0, 1)) if len(y_train) > 0 else np.zeros(NUM_ZONES)
        slot_means = np.empty((7, slots_per_day, NUM_ZONES), dtype=np.float32)
        for d in range(7):
            for s in range(slots_per_day):
                if counts[d, s] > 0:
                    slot_means[d, s] = (sums[d, s] / counts[d, s]).astype(np.float32)
                else:
                    slot_means[d, s] = global_means.astype(np.float32)
        return cls(
            slot_means=slot_means,
            global_zone_means=global_means,
            step_s=step_s,
            timezone=timezone,
        )

    def predict_batch_array(
        self,
        history: np.ndarray,
        *,
        issued_at: Sequence[str] | None = None,
    ) -> np.ndarray:
        validate_feature_tensor(history)
        batch_size = history.shape[0]
        if issued_at is None:
            preds = np.broadcast_to(
                self.global_zone_means[None, None, :],
                (batch_size, FORECAST_HORIZON_STEPS, NUM_ZONES),
            ).copy()
            return np.maximum(preds, 0.0).astype(np.float32)

        if len(issued_at) != batch_size:
            raise ValueError("issued_at length must match batch size")
        tz = ZoneInfo(self.timezone)
        out = np.empty((batch_size, FORECAST_HORIZON_STEPS, NUM_ZONES), dtype=np.float32)
        for b_idx, ts_str in enumerate(issued_at):
            issued_dt = parse_kst_timestamp(ts_str)
            for h in range(FORECAST_HORIZON_STEPS):
                target_start = (issued_dt + timedelta(seconds=h * self.step_s)).astimezone(tz)
                dow = target_start.weekday()
                sec_in_day = (
                    target_start.hour * 3600 + target_start.minute * 60 + target_start.second
                )
                slot = (sec_in_day // self.step_s) % self.slots_per_day
                out[b_idx, h] = self.slot_means[dow, slot]
        return np.maximum(out, 0.0).astype(np.float32)


class BaselineForecastProvider:
    """Wraps any baseline model into the frozen common.protocols.ForecastProvider interface."""

    def __init__(
        self,
        baseline: _BaseBaseline,
        *,
        data_version: str = "synth_v1",
        step_s: int = 300,
    ) -> None:
        self.baseline = baseline
        self.data_version = data_version
        self.step_s = step_s

    def predict(
        self,
        as_of: datetime,
        history: np.ndarray[Any, np.dtype[np.float32]],
        known_external: Mapping[str, Any] | None = None,
    ) -> ForecastBatch:
        as_of_kst = parse_kst_timestamp(as_of)
        if known_external is not None and "available_timestamps" in known_external:
            assert_no_future_leakage(
                as_of_kst, known_external["available_timestamps"], label="known_external"
            )
        validate_feature_tensor(history)
        issued_list = [format_kst_timestamp(as_of_kst)] * int(history.shape[0])
        preds = self.baseline.predict_batch_array(history, issued_at=issued_list)
        return ForecastBatch(
            issued_at=issued_list,
            predictions=preds.tolist(),
            step_s=self.step_s,
            zone_order=list(ZONE_IDS),
            model_version=self.baseline.model_version,
            data_version=self.data_version,
            feature_schema_hash=FEATURE_SCHEMA_HASH,
            is_test_fixture=False,
        )
