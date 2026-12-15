"""Hybrid GRU with a differentiable leaf water balance (family E, DEC-044).

Instead of predicting the wetness of each hour directly, the network predicts the **leaf
properties** that drive the physical simulator of :mod:`leafwet.data.simulation`:

* ``delta``: how much colder (night) or warmer (sun) the leaf is than the unsheltered ``i5``;
* ``k_scale``: how easily water evaporates through the leaf boundary layer;
* ``activity``: the surface activity that sets the humidity at which dew starts.

A differentiable water film then turns the hourly weather and those properties into wet
fractions. The physics is therefore not an input the network may ignore: rain, evaporation and
the film memory are inside the forward pass. A small, bounded correction head may still adjust
the daily sum, because the film model is deliberately simple.

The training objective is the L1 error of the daily sum (the competition metric) plus an
optional hourly binary cross-entropy against ``h`` and a mild prior that keeps the learned
properties close to their physical defaults.
"""

import os
import tempfile
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_TARGET,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOURLY_TARGET,
    STATION_COLUMN,
)
from leafwet.data.engineered import KMH_PER_MS, MAX_RH, TETENS_A, TETENS_B, TETENS_E0
from leafwet.models.base import BaseModel
from leafwet.models.registry import register
from leafwet.models.yanis_bigru import (
    HOURS,
    KEYS,
    MIN_STD,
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
    "context_days": 2,
    "hidden_size": 64,
    "num_layers": 2,
    "static_size": 32,
    "property_size": 32,
    "dropout": 0.2,
    "max_cooling": 6.0,
    "max_heating": 15.0,
    "conductance": 0.42,
    "min_wind": 0.1,
    "activity_min": 0.8,
    "activity_max": 1.0,
    "log_scale_limit": 2.0,
    "capacity": 0.2,
    "wet_film": 0.005,
    "max_correction": 2.0,
    "property_weight": 1e-3,
    "hourly_weight": 1.0,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "clip_norm": 1.0,
    "batch_size": 512,
    "max_epochs": 60,
    "patience": 8,
    "device": "auto",
}
"""Default hyperparameters (overridden by ``configs/models/yanis_leafgru.yaml``)."""

DAILY_CONTEXT_FLAG = "daily_context"
"""Flag adding the daily inputs, site and season next to the hourly sequence."""

PHYSICS_INPUTS = ("t", "u", "rr", "vt", "i5")
"""Raw hourly variables used by the water balance (``i5`` falls back to ``t``)."""

VALID_CHANNEL = len(PHYSICS_INPUTS)
"""Channel of the physics tensor holding the 0/1 validity flag."""

PREDICT_BATCH = 4096
"""Station-days per batch without gradients."""

EPS = 1e-6
"""Floor used before logarithms and binary cross-entropies."""


@dataclass(frozen=True)
class HybridPhysics:
    """Fixed physical constants of the differentiable leaf.

    Attributes:
        capacity: Largest water film the leaf holds (mm).
        wet_film: Film above which the leaf is considered wet (mm).
        conductance: Base vapour conductance (mm h⁻¹ kPa⁻¹ at 1 m/s).
        min_wind: Lowest wind speed used (m/s).
        activity_min: Lower bound of the learned surface activity.
        activity_max: Upper bound of the learned surface activity.
        max_cooling: Largest learned leaf cooling below ``i5`` (°C).
        max_heating: Largest learned leaf heating above ``i5`` (°C).
        log_scale_limit: Bound of ``log(k_scale)``.
        max_correction: Bound of the learned daily correction (hours).
    """

    capacity: float
    wet_film: float
    conductance: float
    min_wind: float
    activity_min: float
    activity_max: float
    max_cooling: float
    max_heating: float
    log_scale_limit: float
    max_correction: float

    def __post_init__(self) -> None:
        """Reject constants that would make the water balance undefined.

        Raises:
            ValueError: If a bound is invalid or ``wet_film`` is outside the capacity.
        """
        if not 0 <= self.wet_film < self.capacity:
            raise ValueError("wet_film must be in [0, capacity)")
        if self.conductance <= 0 or self.min_wind <= 0:
            raise ValueError("conductance and min_wind must be positive")
        if not 0 < self.activity_min <= self.activity_max <= 1:
            raise ValueError("activity bounds must satisfy 0 < min <= max <= 1")
        if self.max_cooling < 0 or self.max_heating < 0:
            raise ValueError("max_cooling and max_heating must be >= 0")
        if self.log_scale_limit <= 0 or self.max_correction < 0:
            raise ValueError("log_scale_limit must be positive and max_correction >= 0")


def saturation_pressure(temperature: torch.Tensor) -> torch.Tensor:
    """Saturation vapour pressure (Tetens).

    Args:
        temperature: Temperature (°C).

    Returns:
        Pressure (kPa).
    """
    return TETENS_E0 * torch.exp(TETENS_A * temperature / (temperature + TETENS_B))


def wet_fraction(start: torch.Tensor, net: torch.Tensor, wet_film: float) -> torch.Tensor:
    """Part of an hour spent above the wet film when the film changes linearly.

    This is the differentiable counterpart of
    :func:`leafwet.data.simulation._wet_fraction`.

    Args:
        start: Film at the start of the hour (mm).
        net: Net gain over the hour (mm), negative when drying.
        wet_film: Film above which the leaf is wet (mm).

    Returns:
        Wet fraction in [0, 1].
    """
    above = start - wet_film
    positive = net > 0
    rising = torch.where(
        above >= 0,
        torch.ones_like(net),
        torch.clamp(1.0 + above / net.clamp_min(EPS), 0.0, 1.0),
    )
    falling = torch.where(
        above <= 0,
        torch.zeros_like(net),
        torch.where(
            above + net >= 0,
            torch.ones_like(net),
            above / (-net).clamp_min(EPS),
        ),
    )
    return torch.where(positive, rising, falling)


def water_balance(
    net: torch.Tensor,
    valid: torch.Tensor,
    capacity: float,
    wet_film: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the film balance over a batch of hourly sequences.

    Args:
        net: Net water input per hour ``(batch, hours)`` (rain minus evaporation, mm).
        valid: 0/1 validity flag per hour ``(batch, hours)``.
        capacity: Largest film (mm).
        wet_film: Film above which the leaf is wet (mm).

    Returns:
        ``(wet, film)``: wet fraction ``(batch, hours)`` and film at the end of each hour
        ``(batch, hours)``. Invalid hours reset the film to zero (DEC-012).
    """
    zeros = torch.zeros_like(net)
    usable = valid > 0.5
    wets = []
    films = []
    film = torch.zeros(net.shape[0], dtype=net.dtype, device=net.device)
    for hour in range(net.shape[1]):
        start = film
        fraction = wet_fraction(start, net[:, hour], wet_film)
        fraction = torch.where(usable[:, hour], fraction, zeros[:, hour])
        wets.append(fraction)
        film = torch.where(
            usable[:, hour],
            torch.clamp(start + net[:, hour], 0.0, capacity),
            zeros[:, hour],
        )
        films.append(film)
    return torch.stack(wets, dim=1), torch.stack(films, dim=1)


class LeafGRUNetwork(torch.nn.Module):
    """Bidirectional GRU producing leaf properties, followed by a water balance."""

    def __init__(
        self,
        n_hourly: int,
        n_static: int,
        physics: HybridPhysics,
        hidden_size: int,
        num_layers: int,
        static_size: int,
        property_size: int,
        dropout: float,
    ) -> None:
        """Build the layers.

        Args:
            n_hourly: Hourly input channels.
            n_static: Daily input channels (0: no daily branch).
            physics: Fixed physical constants.
            hidden_size: GRU units per direction.
            num_layers: GRU layers.
            static_size: Width of the daily branch.
            property_size: Hidden width of the property and correction heads.
            dropout: Dropout probability.
        """
        super().__init__()
        self.physics = physics
        self.gru = torch.nn.GRU(
            n_hourly,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.static = None
        width = 2 * hidden_size
        if n_static:
            self.static = torch.nn.Sequential(
                torch.nn.Linear(n_static, static_size),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
            )
            width += static_size
        self.properties = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(width, property_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(property_size, 3),
        )
        self.correction = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(width, property_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(property_size, 1),
        )

    def forward(
        self, hourly: torch.Tensor, static: torch.Tensor, physics: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Predict the wet fraction of every hour and the daily duration.

        Args:
            hourly: Scaled hourly inputs ``(batch, hours, channels)``.
            static: Scaled daily inputs ``(batch, inputs)``.
            physics: Raw physics inputs and validity flag ``(batch, hours, 6)``.

        Returns:
            ``(wet, daily, properties)``: wet fraction per hour, corrected daily sum and the
            learned ``(delta, k_scale, activity)`` tensors.
        """
        states = self.gru(hourly)[0]
        if self.static is not None:
            context = self.static(static).unsqueeze(1).expand(-1, states.shape[1], -1)
            joined = torch.cat([states, context], dim=2)
        else:
            joined = states
        raw = self.properties(joined)
        cooling = self.physics.max_cooling * torch.tanh(raw[..., 0])
        heating = self.physics.max_heating * torch.tanh(raw[..., 0])
        delta = torch.where(raw[..., 0] >= 0, heating, cooling)
        log_scale = torch.clamp(
            raw[..., 1], -self.physics.log_scale_limit, self.physics.log_scale_limit
        )
        k_scale = torch.exp(log_scale)
        activity = self.physics.activity_min + (
            self.physics.activity_max - self.physics.activity_min
        ) * torch.sigmoid(raw[..., 2])

        temperature = physics[..., 0]
        humidity = torch.clamp(physics[..., 1], 0.0, MAX_RH)
        rain = torch.clamp(physics[..., 2], min=0.0)
        wind = torch.clamp(physics[..., 3] / KMH_PER_MS, min=self.physics.min_wind)
        surface = physics[..., 4]
        valid = physics[..., VALID_CHANNEL]
        leaf = surface + delta
        flux = (
            self.physics.conductance
            * k_scale
            * torch.sqrt(wind)
            * (
                activity * saturation_pressure(leaf)
                - humidity / MAX_RH * saturation_pressure(temperature)
            )
        )
        net = torch.where(valid > 0.5, rain - flux, torch.zeros_like(rain))
        wet, _ = water_balance(net, valid, self.physics.capacity, self.physics.wet_film)
        physical_daily = wet[:, -HOURS:].sum(dim=1)

        summary = states[:, -HOURS:].mean(dim=1)
        if self.static is not None:
            summary = torch.cat([summary, self.static(static)], dim=1)
        correction = self.physics.max_correction * torch.tanh(self.correction(summary)).squeeze(1)
        daily = torch.clamp(physical_daily + correction, 0.0, 24.0)
        return wet, daily, (delta, k_scale, activity)


class _CostProbe(torch.nn.Module):
    """Network seen as a function of its hourly input only, for the FLOP counter."""

    def __init__(self, network: LeafGRUNetwork, n_static: int) -> None:
        """Wrap a network.

        Args:
            network: Network to measure.
            n_static: Number of daily inputs.
        """
        super().__init__()
        self.network = network
        self.n_static = n_static

    def forward(self, hourly: torch.Tensor) -> torch.Tensor:
        """Run the network with zero daily and physics inputs.

        Args:
            hourly: Hourly input.

        Returns:
            The daily prediction.
        """
        static = hourly.new_zeros(len(hourly), self.n_static)
        physics = hourly.new_zeros(len(hourly), hourly.shape[1], VALID_CHANNEL + 1)
        return self.network(hourly, static, physics)[1]


@register("yanis_leafgru")
class LeafGRUModel(BaseModel):
    """Hybrid GRU whose leaf properties drive a differentiable water balance."""

    def _param(self, key: str) -> Any:
        """Read a hyperparameter, falling back to :data:`DEFAULTS`.

        Args:
            key: Parameter name.

        Returns:
            Its value.
        """
        return self.params.get(key, DEFAULTS[key])

    def _physics(self) -> HybridPhysics:
        """Build the physical constants from the parameters.

        Returns:
            The constants.
        """
        return HybridPhysics(
            capacity=float(self._param("capacity")),
            wet_film=float(self._param("wet_film")),
            conductance=float(self._param("conductance")),
            min_wind=float(self._param("min_wind")),
            activity_min=float(self._param("activity_min")),
            activity_max=float(self._param("activity_max")),
            max_cooling=float(self._param("max_cooling")),
            max_heating=float(self._param("max_heating")),
            log_scale_limit=float(self._param("log_scale_limit")),
            max_correction=float(self._param("max_correction")),
        )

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

    def _physics_frame(self, bundle: DataBundle) -> pd.DataFrame:
        """Raw hourly inputs of the water balance.

        Args:
            bundle: Data.

        Returns:
            Frame with :data:`PHYSICS_INPUTS`, aligned with ``bundle.hourly``.
        """
        return bundle.hourly.reindex(columns=list(PHYSICS_INPUTS)).astype(float)

    def _encode(
        self,
        bundle: DataBundle,
        hourly: pd.DataFrame,
        static: pd.DataFrame,
        physics: pd.DataFrame,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turn the inputs of a bundle into tensors.

        The hours are stored once per station-day; a sequence is a row of day positions, so the
        overlapping windows do not multiply the memory.

        Args:
            bundle: Data.
            hourly: Scaled hourly inputs before scaling.
            static: Daily inputs before scaling.
            physics: Raw physics inputs before scaling.

        Returns:
            ``(days, windows, static, physics)``: scaled hourly days, stored-day positions of
            each sequence, scaled daily inputs and raw physics days with their validity flag.
        """
        stored = pd.MultiIndex.from_frame(bundle.hourly[KEYS].drop_duplicates())
        day = stored.get_indexer(pd.MultiIndex.from_frame(bundle.hourly[KEYS]))
        hour = bundle.hourly[HOUR_COLUMN].to_numpy(dtype=int) - 1
        n_weather = len(self.hourly_names_)
        empty = pd.DataFrame(np.nan, index=[0], columns=self.hourly_names_)
        values = np.empty((len(stored) + 1, HOURS, n_weather + 3), dtype=np.float32)
        values[:, :, :n_weather] = self._scale(empty, "hourly")[0]
        values[:, :, n_weather] = 1.0
        angle = 2 * np.pi * np.arange(HOURS) / HOURS
        values[:, :, n_weather + 1], values[:, :, n_weather + 2] = np.sin(angle), np.cos(angle)
        values[day, hour, :n_weather] = self._scale(hourly, "hourly")
        values[day, hour, n_weather] = hourly.isna().mean(axis=1).to_numpy()

        raw = physics.to_numpy(dtype=float)
        valid = np.isfinite(raw[:, :4]).all(axis=1)
        surface = raw[:, 4]
        raw[:, 4] = np.where(np.isfinite(surface), surface, raw[:, 0])
        raw = np.where(valid[:, None], raw, 0.0)
        physical = np.zeros((len(stored) + 1, HOURS, VALID_CHANNEL + 1), dtype=np.float32)
        physical[day, hour, :VALID_CHANNEL] = raw
        physical[day, hour, VALID_CHANNEL] = valid

        windows = []
        for lag in range(int(self._param("context_days")), -1, -1):
            dates = bundle.daily[DATE_COLUMN] - pd.Timedelta(days=lag)
            keys = pd.MultiIndex.from_arrays([bundle.daily[STATION_COLUMN], dates])
            found = stored.get_indexer(keys)
            windows.append(np.where(found >= 0, found, len(stored)))

        if self.flags.get(DAILY_CONTEXT_FLAG, True):
            missing = static.isna().to_numpy(dtype=np.float32)
            daily = np.concatenate([self._scale(static, "static"), missing], axis=1)
        else:
            daily = np.empty((len(bundle.daily), 0), dtype=np.float32)
        return (
            as_float32_tensor(values, self.device_),
            torch.from_numpy(np.stack(windows, axis=1).astype(np.int64)).to(self.device_),
            as_float32_tensor(daily, self.device_),
            as_float32_tensor(physical, self.device_),
        )

    def _prepare(self, bundle: DataBundle, learn: bool = False) -> tuple[torch.Tensor, ...]:
        """Compute and encode the inputs of a bundle.

        Args:
            bundle: Data.
            learn: Whether to learn the scaling from it first (training bundle only).

        Returns:
            The tensors of :meth:`_encode`.
        """
        hourly = hourly_inputs(bundle, simulator=False)
        static = static_inputs(bundle)
        physics = self._physics_frame(bundle)
        if learn:
            self._learn_scaling(hourly, static)
        static = static.reindex(columns=self.static_names_)
        return self._encode(bundle, hourly, static, physics)

    def _hourly_target(self, bundle: DataBundle) -> torch.Tensor:
        """Hourly wetness of each daily row.

        Args:
            bundle: Training bundle.

        Returns:
            ``(daily rows, 24)`` tensor, NaN where ``h`` is unknown.
        """
        rows = pd.MultiIndex.from_frame(bundle.daily[KEYS])
        row = rows.get_indexer(pd.MultiIndex.from_frame(bundle.hourly[KEYS]))
        hour = bundle.hourly[HOUR_COLUMN].to_numpy(dtype=int) - 1
        target = np.full((len(rows), HOURS), np.nan)
        inside = row >= 0
        target[row[inside], hour[inside]] = bundle.hourly[HOURLY_TARGET].to_numpy()[inside]
        return as_float32_tensor(target, self.device_)

    def _forward(
        self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        """Run the network on some daily rows.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            ``(wet, daily, properties)`` of :meth:`LeafGRUNetwork.forward`.
        """
        days, windows, static, physics = inputs
        positions = windows[rows]
        return self.net_(
            days[positions].flatten(1, 2),
            static[rows],
            physics[positions].flatten(1, 2),
        )

    def _daily(self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
        """Predicted ``dh`` of some daily rows, batch by batch.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            One value in [0, 24] per row.
        """
        batches = torch.split(rows, PREDICT_BATCH)
        return torch.cat([self._forward(inputs, batch)[1] for batch in batches])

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
            valid: Validation bundle for early stopping (None for the final model).
            work_dir: Checkpoint folder; a temporary one is used when None.

        Returns:
            The fitted model, holding the best epoch's weights.
        """
        self.device_ = resolve_device(self._param("device"))
        self.physics_ = self._physics()
        inputs = self._prepare(train, learn=True)
        rows, daily_target = self._known_days(train)
        hourly_target = self._hourly_target(train)
        if valid is not None:
            valid_inputs = self._prepare(valid)
            valid_rows, valid_target = self._known_days(valid)

        self.n_channels_, self.n_static_ = inputs[0].shape[2], inputs[2].shape[1]
        self.net_ = LeafGRUNetwork(
            self.n_channels_,
            self.n_static_,
            self.physics_,
            hidden_size=int(self._param("hidden_size")),
            num_layers=int(self._param("num_layers")),
            static_size=int(self._param("static_size")),
            property_size=int(self._param("property_size")),
            dropout=float(self._param("dropout")),
        ).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=self._param("learning_rate"),
            weight_decay=self._param("weight_decay"),
        )
        batch_size = int(self._param("batch_size"))
        hourly_weight = float(self._param("hourly_weight"))
        property_weight = float(self._param("property_weight"))
        last_loss = {"value": float("inf")}

        def batch_loss(batch: torch.Tensor) -> torch.Tensor:
            """L1 daily loss plus hourly BCE and the physical prior.

            Args:
                batch: Positions of the daily rows.

            Returns:
                Scalar loss.
            """
            wet, daily, properties = self._forward(inputs, batch)
            loss = functional.l1_loss(daily, daily_target[batch])
            if hourly_weight > 0:
                target = hourly_target[batch]
                known = ~torch.isnan(target)
                probability = wet[:, -HOURS:].clamp(EPS, 1.0 - EPS)
                entropy = functional.binary_cross_entropy(
                    probability, torch.nan_to_num(target), reduction="none"
                )
                loss = loss + hourly_weight * (entropy * known).sum() / known.sum().clamp(min=1)
            if property_weight > 0:
                delta, k_scale, activity = properties
                prior = (
                    delta.pow(2).mean()
                    + torch.log(k_scale.clamp_min(EPS)).pow(2).mean()
                    + (activity - 0.95).pow(2).mean()
                )
                loss = loss + property_weight * prior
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
            Predictions aligned with ``bundle.daily``.
        """
        self.net_.eval()
        with torch.no_grad():
            rows = torch.arange(len(bundle.daily), device=self.device_)
            output = self._daily(self._prepare(bundle), rows)
        return output.cpu().numpy().astype(float)

    def fit_info(self) -> dict[str, Any]:
        """Report the number of epochs up to the best one.

        Returns:
            ``{"best_epoch": n, "epochs_run": m}`` with ``n`` counted from 1.
        """
        return {"best_epoch": self.best_epoch_, "epochs_run": self.epochs_run_}

    def cost_info(self) -> dict[str, float | int | None]:
        """Trainable weights and forward-pass FLOPs per station-day.

        Returns:
            ``n_parameters`` and ``flops_per_sample`` (counted on the CPU).
        """
        hours = HOURS * (int(self._param("context_days")) + 1)
        probe = _CostProbe(self.net_, self.n_static_).cpu()
        flops = flops_per_sample(probe, torch.zeros(1, hours, self.n_channels_))
        self.net_.to(self.device_)
        return {"n_parameters": count_parameters(self.net_), "flops_per_sample": flops}
