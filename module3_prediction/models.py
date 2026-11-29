"""PyTorch LSTM and GRU multi-horizon demand forecasting models ([B, 24, 120] -> [B, 6, 9])."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.errors import SchemaValidationError
from common.features import FORECAST_HORIZON_STEPS, HISTORY_WINDOW_STEPS, NUM_FEATURES, NUM_ZONES

OutputActivation = Literal["softplus", "relu"]


class _BaseRNNForecaster(nn.Module):
    """Shared encoder + head for LSTMForecaster and GRUForecaster."""

    def __init__(
        self,
        *,
        rnn_type: Literal["lstm", "gru"],
        input_dim: int = NUM_FEATURES,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizon_steps: int = FORECAST_HORIZON_STEPS,
        num_zones: int = NUM_ZONES,
        output_activation: OutputActivation = "softplus",
        effective_history_steps: int = HISTORY_WINDOW_STEPS,
    ) -> None:
        super().__init__()
        if not (1 <= effective_history_steps <= HISTORY_WINDOW_STEPS):
            raise SchemaValidationError(
                f"effective_history_steps must be in 1..{HISTORY_WINDOW_STEPS}, "
                f"got {effective_history_steps}"
            )
        if output_activation not in ("softplus", "relu"):
            raise SchemaValidationError(f"Unsupported output_activation: {output_activation!r}")

        self.rnn_type = rnn_type
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = float(dropout)
        self.horizon_steps = horizon_steps
        self.num_zones = num_zones
        self.output_activation = output_activation
        self.effective_history_steps = effective_history_steps

        self.input_norm = nn.LayerNorm(input_dim)
        rnn_dropout = self.dropout_rate if num_layers > 1 else 0.0
        if rnn_type == "lstm":
            self.rnn: nn.LSTM | nn.GRU = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )
        else:
            self.rnn = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=rnn_dropout,
            )

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(hidden_dim, horizon_steps * num_zones),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != HISTORY_WINDOW_STEPS or x.shape[2] != self.input_dim:
            raise SchemaValidationError(
                f"Expected input [B, {HISTORY_WINDOW_STEPS}, {self.input_dim}], "
                f"got {tuple(x.shape)}"
            )
        if self.effective_history_steps < HISTORY_WINDOW_STEPS:
            x = x[:, -self.effective_history_steps :, :]
        h_in = self.input_norm(x)
        rnn_out, _ = self.rnn(h_in)
        last_hidden = rnn_out[:, -1, :]
        raw = self.head(last_hidden).view(x.shape[0], self.horizon_steps, self.num_zones)
        if self.output_activation == "softplus":
            return F.softplus(raw)
        return F.relu(raw)


class LSTMForecaster(_BaseRNNForecaster):
    """Multi-zone 30-min LSTM forecaster taking [B, 24, 120] -> non-negative [B, 6, 9]."""

    def __init__(
        self,
        *,
        input_dim: int = NUM_FEATURES,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizon_steps: int = FORECAST_HORIZON_STEPS,
        num_zones: int = NUM_ZONES,
        output_activation: OutputActivation = "softplus",
        effective_history_steps: int = HISTORY_WINDOW_STEPS,
    ) -> None:
        super().__init__(
            rnn_type="lstm",
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            horizon_steps=horizon_steps,
            num_zones=num_zones,
            output_activation=output_activation,
            effective_history_steps=effective_history_steps,
        )


class GRUForecaster(_BaseRNNForecaster):
    """Multi-zone 30-min GRU forecaster taking [B, 24, 120] -> non-negative [B, 6, 9]."""

    def __init__(
        self,
        *,
        input_dim: int = NUM_FEATURES,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizon_steps: int = FORECAST_HORIZON_STEPS,
        num_zones: int = NUM_ZONES,
        output_activation: OutputActivation = "softplus",
        effective_history_steps: int = HISTORY_WINDOW_STEPS,
    ) -> None:
        super().__init__(
            rnn_type="gru",
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            horizon_steps=horizon_steps,
            num_zones=num_zones,
            output_activation=output_activation,
            effective_history_steps=effective_history_steps,
        )


def build_model(
    model_type: str,
    *,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    output_activation: OutputActivation = "softplus",
    effective_history_steps: int = HISTORY_WINDOW_STEPS,
) -> LSTMForecaster | GRUForecaster:
    """Construct LSTMForecaster or GRUForecaster with identical architecture budget."""
    kind = model_type.lower().strip()
    if kind == "lstm":
        return LSTMForecaster(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            output_activation=output_activation,
            effective_history_steps=effective_history_steps,
        )
    if kind == "gru":
        return GRUForecaster(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            output_activation=output_activation,
            effective_history_steps=effective_history_steps,
        )
    raise SchemaValidationError(f"Unknown model_type {model_type!r}; expected 'lstm' or 'gru'")
