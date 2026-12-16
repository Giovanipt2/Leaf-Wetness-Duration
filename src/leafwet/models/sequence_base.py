"""Shared training code of the sequence models (family E, DEC-057); infrastructure, not a model.

A subclass usually builds only its encoder (:meth:`SequenceModel.build_encoder`) and inherits the
default network; a model with a different input layout (e.g. raw channels for a graph) can
override :meth:`SequenceModel.build_network` instead. Everything else is common: hourly windows
(:mod:`leafwet.data.sequences`), standardisation learned in ``fit``, the D-loss objective (L1
on the daily sum + ``aux_weight`` × cross-entropy on the hourly ``h``, both masked), AdamW with
gradient clipping, early stopping on the climate-balanced validation MAE (DEC-055), checkpoints
per fold, MPS / CUDA / CPU automatically, float32.

Without a validation bundle (final model) it trains ``max_epochs`` epochs, which ``lw predict``
sets to the CV median best epoch (DEC-025, DEC-056).
"""

import os
import tempfile
from typing import Any, ClassVar, Self

import numpy as np
import torch
from torch import nn

from leafwet.data.bundle import DataBundle
from leafwet.data.climate import load_station_groups, prediction_groups
from leafwet.data.constants import STATION_COLUMN
from leafwet.data.sequences import (
    HOURS_PER_DAY,
    Normaliser,
    SequenceData,
    build_sequence_data,
    fit_normaliser,
    normalised_inputs,
    window_indices,
)
from leafwet.models.base import BaseModel
from leafwet.models.fallback import MonthClimateMedian
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.training.objectives import validation_weights
from leafwet.training.torch_cost import count_parameters
from leafwet.utils.device import as_float32_tensor, resolve_device
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

COMMON_DEFAULTS: dict[str, Any] = {
    "window_hours": 72,
    "context": "full",
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.2,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 256,
    "max_epochs": 60,
    "patience": 8,
    "aux_weight": 0.1,
    "grad_clip": 1.0,
    "device": "auto",
}
"""Parameters shared by every sequence model (subclasses add their own)."""

PREDICT_BATCH = 2048
"""Days per forward pass at prediction time."""


class SequenceNet(nn.Module):
    """Input projection → encoder → per-hour head → 24 hourly fractions of day D."""

    def __init__(self, n_inputs: int, hidden: int, encoder: nn.Module, encoder_out: int) -> None:
        """Assemble the network.

        Args:
            n_inputs: Channels per step (hourly channels + context).
            hidden: Width of the projection.
            encoder: Sequence encoder mapping ``[B, L, hidden]`` to ``[B, L, encoder_out]``.
            encoder_out: Output width of the encoder.
        """
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(n_inputs, hidden), nn.GELU())
        self.encoder = encoder
        self.head = nn.Linear(encoder_out, 1)

    def forward(self, steps: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Hourly wetness fractions of the last 24 steps.

        Args:
            steps: ``[B, L, channels]`` hourly inputs.
            context: ``[B, n_context]`` day context, repeated on every step.

        Returns:
            ``[B, 24]`` fractions in (0, 1).
        """
        repeated = context.unsqueeze(1).expand(-1, steps.shape[1], -1)
        hidden = self.projection(torch.cat([steps, repeated], dim=2))
        encoded = self.encoder(hidden)
        return torch.sigmoid(self.head(encoded[:, -HOURS_PER_DAY:, :]).squeeze(2))


class SequenceModel(BaseModel):
    """Base of the hourly sequence models; subclasses provide the encoder."""

    DEFAULTS: ClassVar[dict[str, Any]] = COMMON_DEFAULTS

    def _param(self, name: str) -> Any:
        """A parameter, or its default.

        Args:
            name: Parameter name.

        Returns:
            The value.
        """
        return self.params.get(name, self.DEFAULTS[name])

    def build_encoder(self, hidden: int, length: int) -> tuple[nn.Module, int]:
        """Build the sequence encoder of the default network.

        Args:
            hidden: Width of the projected inputs.
            length: Window length (steps).

        Returns:
            The encoder and its output width.

        Raises:
            NotImplementedError: If the subclass overrides :meth:`build_network` instead.
        """
        raise NotImplementedError("subclasses provide build_encoder or override build_network")

    def build_network(self, n_channels: int, n_context: int, hidden: int, length: int) -> nn.Module:
        """Build the network mapping raw hourly steps and daily context to 24 fractions.

        The default network projects ``[steps, context]`` at every step, runs the encoder and
        reads the last 24 encoded steps. Subclasses may override this to consume the hourly
        channels and the daily context separately.

        Args:
            n_channels: Hourly input channels of ``steps``.
            n_context: Daily context features.
            hidden: Width of the projected inputs.
            length: Window length (steps).

        Returns:
            A module with ``forward(steps, context) -> [B, 24]`` hourly fractions.
        """
        encoder, encoder_out = self.build_encoder(hidden, length)
        return SequenceNet(n_channels + n_context, hidden, encoder, encoder_out)

    def _tensors(
        self, bundle: DataBundle, data: SequenceData | None = None
    ) -> dict[str, torch.Tensor]:
        """Model-ready tensors of a bundle (grid, context, indices, targets) on the device.

        Args:
            bundle: Bundle to describe.
            data: Its sequence data if already built (avoids building it twice).

        Returns:
            ``grid``, ``context``, ``windows``, ``daily`` and ``hourly`` tensors.
        """
        if data is None:
            data = build_sequence_data(bundle, self._param("context"), self.context_names_)
        grid, context = normalised_inputs(data, self.normaliser_)
        windows = window_indices(data.day_end, int(self._param("window_hours")))
        hourly = data.hourly_target[window_indices(data.day_end, 0)]
        return {
            "grid": as_float32_tensor(grid, self.device_),
            "context": as_float32_tensor(context, self.device_),
            "windows": torch.as_tensor(windows, device=self.device_),
            "daily": as_float32_tensor(data.daily_target, self.device_),
            "hourly": as_float32_tensor(hourly, self.device_),
        }

    def _forward(self, tensors: dict[str, torch.Tensor], rows: torch.Tensor) -> torch.Tensor:
        """Hourly predictions of some days.

        Args:
            tensors: Output of :meth:`_tensors`.
            rows: Day indices.

        Returns:
            ``[len(rows), 24]`` fractions.
        """
        steps = tensors["grid"][tensors["windows"][rows]]
        return self.net_(steps, tensors["context"][rows])

    def _loss(self, hours: torch.Tensor, daily: torch.Tensor, hourly: torch.Tensor) -> torch.Tensor:
        """D-loss: L1 on the daily sum + aux_weight × masked hourly cross-entropy.

        Args:
            hours: Predicted fractions ``[B, 24]``.
            daily: Target ``dh`` ``[B]`` (all known).
            hourly: Target ``h`` ``[B, 24]`` (NaN = masked).

        Returns:
            The scalar loss.
        """
        loss = torch.nn.functional.l1_loss(hours.sum(dim=1), daily)
        weight = float(self._param("aux_weight"))
        known = ~torch.isnan(hourly)
        if weight > 0 and bool(known.any()):
            target = torch.nan_to_num(hourly).clamp(0.0, 1.0)
            cross = torch.nn.functional.binary_cross_entropy(
                hours.clamp(1e-6, 1 - 1e-6), target, reduction="none"
            )
            loss = loss + weight * cross[known].mean()
        return loss

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Train with early stopping on ``valid`` (or ``max_epochs`` epochs without it).

        Args:
            train: Training bundle (hidden targets are NaN).
            valid: Validation bundle (early stopping only); None for the final model.
            work_dir: Checkpoint folder; a temporary one is used when None.

        Returns:
            The fitted model, holding the best epoch's weights.

        Raises:
            ValueError: If no training day has a known target.
        """
        self.device_ = resolve_device(self._param("device"))
        raw = build_sequence_data(train, self._param("context"))
        self.context_names_ = raw.context_names
        self.normaliser_: Normaliser = fit_normaliser(raw)
        train_t = self._tensors(train, raw)
        rows = torch.nonzero(~torch.isnan(train_t["daily"])).squeeze(1)
        if len(rows) == 0:
            raise ValueError("no training day with a known target")
        hidden = int(self._param("hidden_size"))
        length = int(self._param("window_hours")) + HOURS_PER_DAY
        self.net_ = self.build_network(
            int(train_t["grid"].shape[1]),
            int(train_t["context"].shape[1]),
            hidden,
            length,
        ).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=float(self._param("learning_rate")),
            weight_decay=float(self._param("weight_decay")),
        )
        valid_t = self._tensors(valid) if valid is not None else None
        if valid_t is not None:
            valid_rows = torch.nonzero(~torch.isnan(valid_t["daily"])).squeeze(1)
            stations = valid.daily[STATION_COLUMN].to_numpy()[valid_rows.cpu().numpy()]
            valid_w = as_float32_tensor(
                validation_weights(stations, load_station_groups()), self.device_
            )
        batch_size, clip = int(self._param("batch_size")), float(self._param("grad_clip"))
        last_loss = {"value": float("inf")}

        def train_one_epoch(epoch: int) -> float:
            """One shuffled pass over the training days.

            Args:
                epoch: Epoch index (order comes from the seeded generator).

            Returns:
                Mean training loss.
            """
            self.net_.train()
            order = rows[torch.randperm(len(rows), device="cpu").to(self.device_)]
            losses = []
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad()
                hours = self._forward(train_t, batch)
                loss = self._loss(hours, train_t["daily"][batch], train_t["hourly"][batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), clip)
                optimizer.step()
                losses.append(loss.item())
            last_loss["value"] = float(np.mean(losses))
            return last_loss["value"]

        def evaluate() -> float:
            """Climate-balanced validation MAE (or the training loss without validation).

            Returns:
                The early-stopping metric.
            """
            if valid_t is None:
                return last_loss["value"]
            self.net_.eval()
            with torch.no_grad():
                errors = []
                for start in range(0, len(valid_rows), PREDICT_BATCH):
                    batch = valid_rows[start : start + PREDICT_BATCH]
                    daily = self._forward(valid_t, batch).sum(dim=1)
                    errors.append((daily - valid_t["daily"][batch]).abs())
                error = torch.cat(errors)
            return float((error * valid_w).sum() / valid_w.sum())

        patience = int(self._param("patience")) if valid is not None else int(1e9)
        with tempfile.TemporaryDirectory() as scratch:
            result = train_with_checkpoints(
                self.net_,
                optimizer,
                train_one_epoch,
                evaluate,
                max_epochs=int(self._param("max_epochs")),
                early_stopping=EarlyStopping(patience=patience),
                checkpointer=Checkpointer(work_dir if work_dir is not None else scratch),
                on_epoch_end=lambda row, history: logger.info("epoch %s", row),
            )
        self.best_epoch_ = result.best_epoch + 1
        self.epochs_run_ = result.epochs_run
        self.fallback_ = MonthClimateMedian(prediction_groups()).fit(train.daily)
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict ``dh`` (sum of the 24 hourly fractions); fill any gap with the fallback.

        Args:
            bundle: Days to predict.

        Returns:
            Predictions aligned with ``bundle.daily``.
        """
        tensors = self._tensors(bundle)
        self.net_.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(bundle.daily), PREDICT_BATCH):
                rows = torch.arange(
                    start, min(start + PREDICT_BATCH, len(bundle.daily)), device=self.device_
                )
                outputs.append(self._forward(tensors, rows).sum(dim=1).cpu())
        values = torch.cat(outputs).numpy().astype(float)
        return self.fallback_.fill(values, bundle.daily.reset_index(drop=True))

    def fit_info(self) -> dict[str, Any]:
        """Epochs up to the best one (its CV median = the final model's ``max_epochs``).

        Returns:
            ``{"best_epoch": n, "epochs_run": m}``.
        """
        return {"best_epoch": self.best_epoch_, "epochs_run": self.epochs_run_}

    def cost_info(self) -> dict[str, float | int | None]:
        """Trainable weights (FLOPs of recurrent / attention layers are not counted here).

        Returns:
            ``n_parameters`` and ``flops_per_sample`` (None).
        """
        return {"n_parameters": count_parameters(self.net_), "flops_per_sample": None}
