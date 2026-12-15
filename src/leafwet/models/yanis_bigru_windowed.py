"""Warm-started sliding-window GRU on hourly sequences (family E).

For each station-day ``D`` a unidirectional GRU reads a ``2 * delta_hours`` window: the first
``delta_hours`` hours are a warm-up (burn-in) phase that builds the hidden state from recent
weather and simulator context, and the second ``delta_hours`` hours are the predicted horizon.
Only the post-warm-up horizon is supervised, so the loss is masked to the prediction window and
the network never reads hours after the horizon.

``delta_hours = 36`` is the hourly decorrelation time assumed from the training data: the hourly
autocorrelation of ``h`` reaches its first near-null trough at lag 36 h (0.097; the first lag
below 0.10, while the diurnal cycle keeps the raw correlation positive at multiples of 24 h).
The resulting ``2 * delta_hours = 72`` h window matches the EDA D-window (48–72 h before the
day). A window starts ``delta_hours`` hours before ``D``, so its horizon starts at 00:00 of
``D``; the first 24 hours of the horizon are the predicted day, and the remaining
``delta_hours - 24`` hours are supervised only by the hourly cross-entropy when their targets
are known. ``dh`` is the sum of the sigmoids of those 24 hours.

Inputs follow :mod:`leafwet.models.yanis_bigru`: hourly weather plus the optional simulator
channels (flag ``simulator``), the hour of the day (sine, cosine), the share of missing inputs
and, with flag ``daily_context``, the encoded daily inputs, site and season projected to a
static vector concatenated to every horizon state. Medians and standardisation are learned in
``fit`` from the training bundle only. The loss is the L1 error of the daily sum plus
``hourly_weight`` times the hourly cross-entropy of the post-warm-up horizon (masked where
``h`` is unknown). Missing hours and days are imputed and masked, so predictions are finite.
"""

import os
import tempfile
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_TARGET,
    DATE_COLUMN,
    HOUR_START_COLUMN,
    HOURLY_TARGET,
    STATION_COLUMN,
)
from leafwet.models.base import BaseModel
from leafwet.models.registry import register
from leafwet.models.yanis_bigru import (
    DAILY_CONTEXT_FLAG,
    HOURS,
    MIN_STD,
    PREDICT_BATCH,
    SIMULATOR_FLAG,
    hourly_inputs,
    static_inputs,
)
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.training.torch_cost import count_parameters, flops_per_sample
from leafwet.utils.device import as_float32_tensor, resolve_device
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "delta_hours": 36,
    "hidden_size": 64,
    "num_layers": 2,
    "static_size": 32,
    "head_size": 64,
    "dropout": 0.2,
    "hourly_weight": 1.0,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "clip_norm": 1.0,
    "batch_size": 512,
    "max_epochs": 60,
    "patience": 8,
    "device": "auto",
}
"""Default hyperparameters (overridden by ``configs/models/yanis_bigru_windowed.yaml``)."""

HOUR_NS = 3_600_000_000_000
"""Nanoseconds in one hour (times are converted to integer hour numbers)."""


def _hour_numbers(values: pd.Series) -> np.ndarray:
    """Convert timestamps to integer hours since the Unix epoch.

    Args:
        values: Timestamp series.

    Returns:
        Array of integer hour numbers.
    """
    return values.to_numpy(dtype="datetime64[ns]").astype(np.int64) // HOUR_NS


class WindowedGRUNetwork(torch.nn.Module):
    """Unidirectional GRU with a warm-up prefix and a sequence-to-sequence horizon head."""

    def __init__(
        self,
        n_hourly: int,
        n_static: int,
        delta_hours: int,
        hidden_size: int,
        num_layers: int,
        static_size: int,
        head_size: int,
        dropout: float,
    ) -> None:
        """Build the layers.

        Args:
            n_hourly: Hourly input channels.
            n_static: Daily inputs (0: no daily branch).
            delta_hours: Length of the warm-up prefix and of the predicted horizon.
            hidden_size: GRU units.
            num_layers: GRU layers.
            static_size: Width of the daily branch.
            head_size: Hidden width of the hourly output head.
            dropout: Dropout probability (between GRU layers, daily branch and head).
        """
        super().__init__()
        self.delta_hours = delta_hours
        self.gru = torch.nn.GRU(
            n_hourly,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.static = None
        width = hidden_size
        if n_static:
            self.static = torch.nn.Sequential(
                torch.nn.Linear(n_static, static_size), torch.nn.ReLU(), torch.nn.Dropout(dropout)
            )
            width += static_size
        self.head = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(width, head_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(head_size, 1),
        )

    def forward(self, hourly: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """Wetness logits of the post-warm-up horizon.

        Args:
            hourly: ``(batch, 2 * delta_hours, channels)``, warm-up first.
            static: ``(batch, daily inputs)``.

        Returns:
            ``(batch, delta_hours)`` logits of the hours after the warm-up.
        """
        states = self.gru(hourly)[0][:, self.delta_hours :]
        if self.static is not None:
            context = self.static(static).unsqueeze(1).expand(-1, states.shape[1], -1)
            states = torch.cat([states, context], dim=2)
        return self.head(states).squeeze(2)


class _CostProbe(torch.nn.Module):
    """Network seen as a function of its hourly input only, for the FLOP counter."""

    def __init__(self, network: WindowedGRUNetwork, n_static: int) -> None:
        """Wrap a network.

        Args:
            network: Network to measure.
            n_static: Number of daily inputs.
        """
        super().__init__()
        self.network = network
        self.n_static = n_static

    def forward(self, hourly: torch.Tensor) -> torch.Tensor:
        """Run the network with zero daily inputs.

        Args:
            hourly: Hourly input.

        Returns:
            The horizon logits.
        """
        return self.network(hourly, hourly.new_zeros(len(hourly), self.n_static))


@register("yanis_bigru_windowed")
class WindowedGRUModel(BaseModel):
    """Warm-started sliding-window GRU predicting hourly wetness after a burn-in prefix."""

    def _param(self, key: str) -> Any:
        """Read a hyperparameter, falling back to :data:`DEFAULTS`.

        Args:
            key: Parameter name.

        Returns:
            Its value.
        """
        return self.params.get(key, DEFAULTS[key])

    def _delta_hours(self) -> int:
        """Read and validate the warm-up / horizon length.

        Returns:
            ``delta_hours`` as an integer.

        Raises:
            ValueError: If ``delta_hours`` is shorter than one day.
        """
        delta = int(self._param("delta_hours"))
        if delta < HOURS:
            raise ValueError(f"delta_hours must be >= {HOURS}, got {delta}")
        return delta

    def _learn_scaling(self, hourly: pd.DataFrame, static: pd.DataFrame) -> None:
        """Learn the imputation and standardisation statistics.

        Args:
            hourly: Training hourly inputs.
            static: Training daily inputs.
        """
        self.hourly_names_, self.static_names_ = list(hourly.columns), list(static.columns)
        self.scaling_ = {}
        for name, frame in (("hourly", hourly), ("static", static)):
            medians = frame.median().fillna(0.0)
            filled = frame.fillna(medians)
            self.scaling_[name] = (medians, filled.mean(), filled.std().clip(lower=MIN_STD))

    def _scale(self, frame: pd.DataFrame, name: str) -> np.ndarray:
        """Impute and standardise inputs with the learned statistics.

        Args:
            frame: Inputs.
            name: ``"hourly"`` or ``"static"``.

        Returns:
            Float32 array without NaN.
        """
        medians, means, stds = self.scaling_[name]
        return ((frame.fillna(medians) - means) / stds).to_numpy(dtype=np.float32)

    def _encode(
        self, bundle: DataBundle, hourly: pd.DataFrame, static: pd.DataFrame
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turn the inputs of a bundle into flat padded station grids and window starts.

        Each station's hourly inputs are placed on one continuous regular grid from
        ``first_day - delta_hours`` to ``last_day + delta_hours``. A station-day window is a
        contiguous slice of ``2 * delta_hours`` positions starting ``delta_hours`` before the
        day; missing hours keep the imputed row, a missing-share of 1 and hour encodings.

        Args:
            bundle: Data.
            hourly: Its hourly inputs.
            static: Its daily inputs.

        Returns:
            ``(hours, starts, static, targets)``: flat grid ``(grid hours, channels)``; index of
            each daily row's window start ``(daily rows,)``; daily inputs ``(daily rows, inputs)``;
            hourly wetness target on the same flat grid ``(grid hours,)``.
        """
        hourly = hourly.reset_index(drop=True)
        n_weather = len(self.hourly_names_)
        scaled_hourly = self._scale(hourly, "hourly")
        missing_hourly = hourly.isna().mean(axis=1).to_numpy(dtype=np.float32)
        hourly_station = bundle.hourly[STATION_COLUMN].to_numpy()
        hourly_time = _hour_numbers(bundle.hourly[HOUR_START_COLUMN])
        if HOURLY_TARGET in bundle.hourly:
            hourly_target = bundle.hourly[HOURLY_TARGET].to_numpy(dtype=np.float32)
        else:
            hourly_target = np.full(len(bundle.hourly), np.nan, dtype=np.float32)
        empty = pd.DataFrame(np.nan, index=[0], columns=self.hourly_names_)
        empty_scaled = self._scale(empty, "hourly")[0]
        delta = self.delta_hours_
        daily_station = bundle.daily[STATION_COLUMN].to_numpy()
        daily_time = _hour_numbers(bundle.daily[DATE_COLUMN])
        window_start = np.empty(len(bundle.daily), dtype=np.int64)
        values_parts: list[np.ndarray] = []
        target_parts: list[np.ndarray] = []
        offset = 0
        for station in pd.unique(daily_station):
            daily_rows = np.flatnonzero(daily_station == station)
            dates = daily_time[daily_rows]
            first = int(dates.min()) - delta
            last = int(dates.max()) + delta
            n_hours = last - first
            hours = first + np.arange(n_hours, dtype=np.int64)
            angle = 2 * np.pi * (hours % HOURS) / HOURS
            block = np.empty((n_hours, n_weather + 3), dtype=np.float32)
            block[:, :n_weather] = empty_scaled
            block[:, n_weather] = 1.0
            block[:, n_weather + 1] = np.sin(angle).astype(np.float32)
            block[:, n_weather + 2] = np.cos(angle).astype(np.float32)
            target_block = np.full(n_hours, np.nan, dtype=np.float32)
            station_hourly = np.flatnonzero(hourly_station == station)
            if len(station_hourly):
                local = hourly_time[station_hourly] - first
                keep = (local >= 0) & (local < n_hours)
                if keep.any():
                    selected = station_hourly[keep]
                    positions = local[keep]
                    block[positions, :n_weather] = scaled_hourly[selected]
                    block[positions, n_weather] = missing_hourly[selected]
                    target_block[positions] = hourly_target[selected]
            values_parts.append(block)
            target_parts.append(target_block)
            window_start[daily_rows] = offset + dates - delta - first
            offset += n_hours

        if values_parts:
            values = np.concatenate(values_parts, axis=0)
            targets = np.concatenate(target_parts, axis=0)
        else:
            values = np.empty((0, n_weather + 3), dtype=np.float32)
            targets = np.empty((0,), dtype=np.float32)

        if self.flags.get(DAILY_CONTEXT_FLAG, True):
            missing = static.isna().to_numpy(dtype=np.float32)
            daily = np.concatenate([self._scale(static, "static"), missing], axis=1)
        else:
            daily = np.empty((len(bundle.daily), 0), dtype=np.float32)
        return (
            as_float32_tensor(values, self.device_),
            torch.from_numpy(window_start).to(torch.int64).to(self.device_),
            as_float32_tensor(daily, self.device_),
            as_float32_tensor(targets, self.device_),
        )

    def _prepare(self, bundle: DataBundle, learn: bool = False) -> tuple[torch.Tensor, ...]:
        """Compute and encode the inputs of a bundle.

        Args:
            bundle: Data.
            learn: Whether to learn the scaling from it first (training bundle only).

        Returns:
            The tensors of :meth:`_encode`.
        """
        hourly = hourly_inputs(bundle, self.flags.get(SIMULATOR_FLAG, True))
        static = static_inputs(bundle)
        if learn:
            self._learn_scaling(hourly, static)
        static = static.reindex(columns=self.static_names_)
        return self._encode(bundle, hourly, static)

    def _logits(self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
        """Run the network on some daily rows.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            ``(rows, delta_hours)`` logits of the post-warm-up horizon.
        """
        values, starts, static, _ = inputs
        offsets = torch.arange(2 * self.delta_hours_, device=values.device)
        indices = starts[rows].unsqueeze(1) + offsets
        return self.net_(values[indices], static[rows])

    def _horizon_target(self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
        """Hourly wetness targets of the post-warm-up horizon.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            ``(rows, delta_hours)`` targets, NaN where ``h`` is unknown.
        """
        _, starts, _, targets = inputs
        offsets = torch.arange(self.delta_hours_, device=targets.device)
        start = starts[rows] + self.delta_hours_
        return targets[start.unsqueeze(1) + offsets]

    def _daily(self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
        """Predicted ``dh`` of some daily rows, batch by batch.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            One value in [0, 24] per row: the sum of the 24 predicted hourly wet fractions.
        """
        batches = torch.split(rows, PREDICT_BATCH)
        return torch.cat([self._logits(inputs, b).sigmoid()[:, :HOURS].sum(dim=1) for b in batches])

    def _known_days(self, bundle: DataBundle) -> tuple[torch.Tensor, torch.Tensor]:
        """Daily rows with a known target.

        Args:
            bundle: Data.

        Returns:
            ``(rows, dh of every daily row)``.
        """
        target = bundle.daily[DAILY_TARGET].to_numpy(dtype=float)
        rows = torch.from_numpy(np.flatnonzero(~np.isnan(target))).to(self.device_)
        return rows, as_float32_tensor(target, self.device_)

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Train with early stopping on ``valid`` (or a fixed number of epochs without it).

        Args:
            train: Training bundle.
            valid: Validation bundle (early stopping); None for the final model.
            work_dir: Checkpoint folder; a temporary one is used when None.

        Returns:
            The fitted model, holding the best epoch's weights.
        """
        self.device_ = resolve_device(self._param("device"))
        self.delta_hours_ = self._delta_hours()
        inputs = self._prepare(train, learn=True)
        rows, daily_target = self._known_days(train)
        if valid is not None:
            valid_inputs = self._prepare(valid)
            valid_rows, valid_target = self._known_days(valid)

        self.n_channels_, self.n_static_ = inputs[0].shape[1], inputs[2].shape[1]
        self.net_ = WindowedGRUNetwork(
            self.n_channels_,
            self.n_static_,
            delta_hours=self.delta_hours_,
            hidden_size=int(self._param("hidden_size")),
            num_layers=int(self._param("num_layers")),
            static_size=int(self._param("static_size")),
            head_size=int(self._param("head_size")),
            dropout=float(self._param("dropout")),
        ).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=self._param("learning_rate"),
            weight_decay=self._param("weight_decay"),
        )
        batch_size = int(self._param("batch_size"))
        hourly_weight = float(self._param("hourly_weight"))
        last_loss = {"value": float("inf")}

        def batch_loss(batch: torch.Tensor) -> torch.Tensor:
            """L1 loss of the daily sum plus the weighted masked hourly cross-entropy.

            Only the post-warm-up horizon is scored: the first ``delta_hours`` outputs do not
            exist, and the hourly target mask hides missing ``h`` values.

            Args:
                batch: Positions of the daily rows.

            Returns:
                Scalar loss.
            """
            logits = self._logits(inputs, batch)
            predicted = logits.sigmoid()[:, :HOURS].sum(dim=1)
            loss = functional.l1_loss(predicted, daily_target[batch])
            if hourly_weight > 0:
                target = self._horizon_target(inputs, batch)
                known = ~torch.isnan(target)
                entropy = functional.binary_cross_entropy_with_logits(
                    logits, torch.nan_to_num(target), reduction="none"
                )
                loss = loss + hourly_weight * (entropy * known).sum() / known.sum().clamp(min=1)
            return loss

        def train_one_epoch(epoch: int) -> float:
            """Shuffle and run one pass of mini-batches.

            Args:
                epoch: Epoch index (unused; the order comes from the seeded generator).

            Returns:
                Mean training loss.
            """
            order = rows[torch.randperm(len(rows)).to(self.device_)]
            losses = []
            for batch in torch.split(order, batch_size):
                optimizer.zero_grad()
                loss = batch_loss(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.net_.parameters(), float(self._param("clip_norm"))
                )
                optimizer.step()
                losses.append(loss.detach())
            last_loss["value"] = torch.stack(losses).mean().item()
            return last_loss["value"]

        def evaluate() -> float:
            """Validation MAE, or the epoch's training loss without validation.

            Returns:
                The metric used by early stopping.
            """
            if valid is None:
                return last_loss["value"]
            prediction = self._daily(valid_inputs, valid_rows)
            return functional.l1_loss(prediction, valid_target[valid_rows]).item()

        patience = self._param("patience") if valid is not None else self._param("max_epochs")
        with tempfile.TemporaryDirectory() as scratch:
            result = train_with_checkpoints(
                self.net_,
                optimizer,
                train_one_epoch,
                evaluate,
                max_epochs=int(self._param("max_epochs")),
                early_stopping=EarlyStopping(patience=int(patience)),
                checkpointer=Checkpointer(work_dir if work_dir is not None else scratch),
                on_epoch_end=lambda row, history: logger.info("epoch %s", row),
            )
        self.best_epoch_ = result.best_epoch + 1  # epochs needed to reach the best one
        self.epochs_run_ = result.epochs_run
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict with the best epoch's weights.

        Args:
            bundle: Days to predict.

        Returns:
            Predictions aligned with ``bundle.daily`` in [0, 24].
        """
        self.net_.eval()
        with torch.no_grad():
            rows = torch.arange(len(bundle.daily), device=self.device_)
            output = self._daily(self._prepare(bundle), rows)
        return output.cpu().numpy().astype(float)

    def fit_info(self) -> dict[str, Any]:
        """Report the number of epochs up to the best one (its CV median = final ``max_epochs``).

        Returns:
            ``{"best_epoch": n, "epochs_run": m}`` with ``n`` counted from 1.
        """
        return {"best_epoch": self.best_epoch_, "epochs_run": self.epochs_run_}

    def cost_info(self) -> dict[str, float | int | None]:
        """Trainable weights and forward-pass FLOPs per station-day.

        Returns:
            ``n_parameters`` and ``flops_per_sample`` (counted on the CPU).
        """
        hours = 2 * self.delta_hours_
        probe = _CostProbe(self.net_, self.n_static_).cpu()
        flops = flops_per_sample(probe, torch.zeros(1, hours, self.n_channels_))
        self.net_.to(self.device_)
        return {"n_parameters": count_parameters(self.net_), "flops_per_sample": flops}
