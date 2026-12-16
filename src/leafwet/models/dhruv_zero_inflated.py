"""36-hour hurdle LSTM for zero-inflated daily leaf-wetness duration."""

import os
import tempfile
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from leafwet.data.bundle import DataBundle
from leafwet.models.dhruv_lstm import DEFAULTS as LSTM_DEFAULTS
from leafwet.models.dhruv_lstm import (
    MIN_STD,
    STATIC_FEATURES,
    WINDOW_HOURS,
    LSTMModel,
    _binary_geographic_feature_indices,
    _climate_station_weights,
    _column_medians,
)
from leafwet.models.registry import register
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.training.torch_cost import count_parameters, flops_per_sample
from leafwet.utils.device import resolve_device
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

ZERO_INFLATED_DEFAULTS: dict[str, Any] = {
    "wet_epsilon": 0.05,
    "wet_probability_threshold": 0.35,
    "tune_wet_probability_threshold": False,
    "threshold_grid_step": 0.025,
    "classifier_loss_weight": 0.25,
    "conditional_loss_weight": 0.1,
}


class HurdleLSTMNet(nn.Module):
    """Shared sequence encoder with a wet-day classifier and positive-duration head."""

    def __init__(
        self,
        input_size: int,
        static_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        """Build the recurrent encoder and two daily output heads."""
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        head_size = hidden_size + static_size
        self.wet_logit = nn.Linear(head_size, 1)
        self.duration_logit = nn.Linear(head_size, 1)

    def forward(
        self, x: torch.Tensor, static: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return wet-day logits and conditional duration in hours."""
        _, (hidden, _) = self.lstm(x)
        if static is None:
            static = x.new_zeros((len(x), self.wet_logit.in_features - hidden.shape[-1]))
        representation = torch.cat([hidden[-1], static], dim=1)
        probability_logit = self.wet_logit(representation).squeeze(-1)
        conditional_duration = 24.0 * torch.sigmoid(self.duration_logit(representation).squeeze(-1))
        return probability_logit, conditional_duration


@register("dhruv_zero_inflated")
class ZeroInflatedLSTM(LSTMModel):
    """Predict daily ``dh`` as wet-day probability times conditional wet duration.

    The inherited feature pipeline creates 36-hour weather sequences and adds the project's
    input-only physical features (dew-point depression, VPD, rain/humidity summaries, cooling,
    calendar, and recent-history features). The classifier target is daily ``dh > epsilon`` so
    the two stages directly address the competition's daily target.
    """

    def _param(self, key: str) -> Any:
        """Read zero-inflated parameters, falling back to the LSTM settings when shared."""
        if key in ZERO_INFLATED_DEFAULTS:
            return self.params.get(key, ZERO_INFLATED_DEFAULTS[key])
        if key in LSTM_DEFAULTS:
            return self.params.get(key, LSTM_DEFAULTS[key])
        raise KeyError(f"unknown zero-inflated LSTM parameter {key!r}")

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Fit occurrence on all labeled days and duration on positive days only."""
        self.device_ = resolve_device(str(self._param("device")))
        (
            x_train_raw,
            _,
            y_daily_raw,
            present,
            self.feature_names_,
            station_ids,
            static_train_raw,
        ) = self._raw_arrays(train)
        train_climates = self._climate_types(station_ids)
        known_daily = np.isfinite(y_daily_raw)
        if not known_daily.any():
            raise ValueError("training bundle contains no known daily dh targets")

        x_train_raw = x_train_raw[known_daily]
        y_daily_raw = y_daily_raw[known_daily]
        present = present[known_daily]
        station_ids = station_ids[known_daily]
        train_climates = train_climates[known_daily]
        static_train_raw = static_train_raw[known_daily]
        wet_epsilon = float(self._param("wet_epsilon"))
        train_is_wet = y_daily_raw > wet_epsilon
        if not train_is_wet.any():
            raise ValueError("training bundle contains no positive wet-day targets")

        observed_values = x_train_raw[present]
        self.global_medians_ = _column_medians(observed_values)
        self.climate_medians_ = {}
        flat_train = x_train_raw.reshape(-1, x_train_raw.shape[-1])
        for climate in np.unique(train_climates):
            if climate == "outside":
                continue
            sample_mask = np.repeat(train_climates == climate, WINDOW_HOURS) & present.ravel()
            self.climate_medians_[str(climate)] = _column_medians(
                flat_train[sample_mask], fallback=self.global_medians_
            )

        filled_train = self._impute(x_train_raw, train_climates)
        self.means_ = filled_train.reshape(-1, filled_train.shape[-1]).mean(axis=0)
        self.stds_ = np.maximum(
            filled_train.reshape(-1, filled_train.shape[-1]).std(axis=0), MIN_STD
        )
        binary_geo = _binary_geographic_feature_indices(self.feature_names_)
        self.means_[binary_geo] = 0.0
        self.stds_[binary_geo] = 1.0
        x_train = self._encode(x_train_raw, train_climates)

        station_table = train.stations.reindex(columns=STATIC_FEATURES)
        station_values = station_table.to_numpy(dtype=np.float32)
        self.static_medians_ = _column_medians(station_values)
        station_filled = np.where(
            np.isfinite(station_values), station_values, self.static_medians_[None, :]
        )
        self.static_means_ = station_filled.mean(axis=0)
        self.static_stds_ = np.maximum(station_filled.std(axis=0), MIN_STD)
        static_train = self._encode_static(static_train_raw)

        y_train = torch.as_tensor(y_daily_raw, dtype=torch.float32, device=self.device_)
        is_wet = torch.as_tensor(train_is_wet, dtype=torch.bool, device=self.device_)
        if self.flags.get("climate_balanced_objective", False):
            train_weights_np = _climate_station_weights(
                station_ids,
                train_climates,
                other_climate_weight=float(self._param("other_climate_loss_weight")),
            )
        else:
            train_weights_np = np.ones(len(y_daily_raw), dtype=np.float64)
        train_weights = torch.as_tensor(
            train_weights_np, dtype=torch.float32, device=self.device_
        )

        if valid is not None:
            (
                x_valid_raw,
                _,
                y_valid_raw,
                _,
                _,
                valid_station_ids,
                static_valid_raw,
            ) = self._raw_arrays(valid)
            valid_climates = self._climate_types(valid_station_ids)
            valid_known = np.isfinite(y_valid_raw)
            if not valid_known.any():
                raise ValueError("validation bundle contains no known daily dh targets")
            x_valid = self._encode(x_valid_raw[valid_known], valid_climates[valid_known])
            static_valid = self._encode_static(static_valid_raw[valid_known])
            y_valid = torch.as_tensor(
                y_valid_raw[valid_known], dtype=torch.float32, device=self.device_
            )
            valid_weights = torch.as_tensor(
                _climate_station_weights(
                    valid_station_ids[valid_known], valid_climates[valid_known]
                ),
                dtype=torch.float32,
                device=self.device_,
            )
            valid_is_wet = y_valid > wet_epsilon

        self.net_ = HurdleLSTMNet(
            input_size=len(self.feature_names_),
            static_size=len(STATIC_FEATURES),
            hidden_size=int(self._param("hidden_size")),
            num_layers=int(self._param("num_layers")),
            dropout=float(self._param("dropout")),
        ).to(self.device_)
        optimizer = torch.optim.Adam(
            self.net_.parameters(),
            lr=float(self._param("learning_rate")),
            weight_decay=float(self._param("weight_decay")),
        )
        batch_size = int(self._param("batch_size"))
        daily_weight = float(self._param("daily_loss_weight"))
        classifier_weight = float(self._param("classifier_loss_weight"))
        conditional_weight = float(self._param("conditional_loss_weight"))
        probability_threshold = float(self._param("wet_probability_threshold"))
        if not 0.0 <= probability_threshold <= 1.0:
            raise ValueError("wet_probability_threshold must be between 0 and 1")
        tune_threshold = bool(self._param("tune_wet_probability_threshold"))
        threshold_step = float(self._param("threshold_grid_step"))
        if threshold_step <= 0.0 or threshold_step > 1.0:
            raise ValueError("threshold_grid_step must be in (0, 1]")
        if tune_threshold and valid is None:
            raise ValueError("threshold tuning requires a validation bundle")
        selected_threshold = {"value": probability_threshold}
        last_loss = {"value": float("inf")}

        def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            return (values * weights).sum() / weights.sum().clamp_min(MIN_STD)

        def train_one_epoch(epoch: int) -> float:
            order = torch.randperm(len(x_train), device=self.device_)
            losses = []
            self.net_.train()
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                logits, duration = self.net_(x_train[indices], static_train[indices])
                probability = torch.sigmoid(logits)
                batch_wet = is_wet[indices]
                weights = train_weights[indices]

                # The conditional head receives the explicit stage-two regression loss only
                # on wet days. On dry days it is detached from the aggregate loss as well.
                duration_for_daily = torch.where(batch_wet, duration, duration.detach())
                soft_daily = probability * duration_for_daily
                daily_loss = weighted_mean(
                    (soft_daily - y_train[indices]).abs(), weights
                )
                classification_loss = weighted_mean(
                    functional.binary_cross_entropy_with_logits(
                        logits, batch_wet.to(torch.float32), reduction="none"
                    ),
                    weights,
                )
                if batch_wet.any():
                    conditional_loss = weighted_mean(
                        (duration[batch_wet] - y_train[indices][batch_wet]).abs(),
                        weights[batch_wet],
                    )
                else:
                    conditional_loss = duration.sum() * 0.0
                loss = (
                    daily_weight * daily_loss
                    + classifier_weight * classification_loss
                    + conditional_weight * conditional_loss
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            last_loss["value"] = float(np.mean(losses))
            return last_loss["value"]

        def evaluate() -> float:
            if valid is None:
                return last_loss["value"]
            self.net_.eval()
            with torch.no_grad():
                logits, duration = self.net_(x_valid, static_valid)
                probability = torch.sigmoid(logits)
                if tune_threshold:
                    # Select a probability cutoff for daily MAE. The cutoff is a model
                    # parameter, so choose it using the same climate-balanced objective as
                    # validation rather than inheriting an arbitrary default such as 0.35.
                    thresholds = torch.arange(
                        0.0,
                        1.0 + threshold_step / 2.0,
                        threshold_step,
                        dtype=probability.dtype,
                        device=self.device_,
                    ).clamp_max(1.0)
                    predictions = torch.where(
                        probability.unsqueeze(0) >= thresholds.unsqueeze(1),
                        probability.unsqueeze(0) * duration.unsqueeze(0),
                        torch.zeros_like(duration).unsqueeze(0),
                    ).clamp(0.0, 24.0)
                    errors = (predictions - y_valid.unsqueeze(0)).abs()
                    scores = (errors * valid_weights.unsqueeze(0)).sum(dim=1)
                    scores = scores / valid_weights.sum().clamp_min(MIN_STD)
                    best = int(torch.argmin(scores).item())
                    selected_threshold["value"] = float(thresholds[best].item())
                    return float(scores[best].item())

                prediction = torch.where(
                    probability >= probability_threshold,
                    probability * duration,
                    torch.zeros_like(duration),
                ).clamp(0.0, 24.0)
                return weighted_mean((prediction - y_valid).abs(), valid_weights).item()

        patience = (
            int(self._param("patience"))
            if valid is not None
            else int(self._param("max_epochs"))
        )
        with tempfile.TemporaryDirectory() as scratch:
            result = train_with_checkpoints(
                self.net_,
                optimizer,
                train_one_epoch,
                evaluate,
                max_epochs=int(self._param("max_epochs")),
                early_stopping=EarlyStopping(patience=patience),
                checkpointer=Checkpointer(work_dir if work_dir is not None else scratch),
                on_epoch_end=lambda row, history: logger.debug("epoch %s", row),
            )
        self.best_epoch_ = result.best_epoch + 1
        self.epochs_run_ = result.epochs_run
        # The loop restores the best epoch's weights. Re-evaluate that checkpoint so the
        # stored threshold corresponds to the model that will actually be used at prediction.
        if valid is not None and tune_threshold:
            evaluate()
        self.wet_threshold_ = selected_threshold["value"]
        self.train_wet_fraction_ = float(train_is_wet.mean())
        if valid is not None:
            self.validation_wet_fraction_ = float(valid_is_wet.float().mean().item())
            with torch.no_grad():
                self.mean_valid_wet_probability_ = float(
                    torch.sigmoid(self.net_(x_valid, static_valid)[0]).mean().item()
                )
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict daily ``dh``, hard-zeroing days below the fitted wet probability threshold."""
        x_raw, _, _, _, _, station_ids, static_raw = self._raw_arrays(bundle)
        climates = self._climate_types(station_ids)
        self.net_.eval()
        with torch.no_grad():
            logits, duration = self.net_(
                self._encode(x_raw, climates), self._encode_static(static_raw)
            )
            probability = torch.sigmoid(logits)
            prediction = torch.where(
                probability >= self.wet_threshold_,
                probability * duration,
                torch.zeros_like(duration),
            )
        return prediction.cpu().numpy().astype(float).clip(0.0, 24.0)

    def fit_info(self) -> dict[str, Any]:
        """Report fit progress, occurrence rate, and the selected wet-day cutoff."""
        info: dict[str, Any] = {
            "best_epoch": self.best_epoch_,
            "epochs_run": self.epochs_run_,
            "wet_probability_threshold": self.wet_threshold_,
            "train_wet_fraction": self.train_wet_fraction_,
        }
        if hasattr(self, "validation_wet_fraction_"):
            info["validation_wet_fraction"] = self.validation_wet_fraction_
            info["mean_valid_wet_probability"] = self.mean_valid_wet_probability_
        return info

    def cost_info(self) -> dict[str, float | int | None]:
        """Estimate parameters and per-sample operations for the fitted two-head network."""
        example = torch.zeros(1, WINDOW_HOURS, len(self.feature_names_), device=self.device_)
        return {
            "n_parameters": count_parameters(self.net_),
            "flops_per_sample": flops_per_sample(self.net_, example),
        }
