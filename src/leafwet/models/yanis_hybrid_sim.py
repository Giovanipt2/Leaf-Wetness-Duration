"""Leaf water balance calibrated by gradient descent, with an optional neural correction.

The structure is our first simulator (DEC-055, equations below), rewritten so that PyTorch can
differentiate it; its constants are learned on the training stations. Every hour::

    T_leaf = t + cooling · min(i5 − t, 0) + heating · max(i5 − t, 0)
    flux   = k · wind^p · (a · es(T_leaf) − ea)        (× dew_scale when negative: dew)
    W      = clamp(W_previous + rain − flux, 0, capacity)

``dh`` is the sum over the 24 hours of day D of the probability that the leaf is wet. The film
``W`` is carried over from hour to hour from ``context_days`` days before D.

Two versions, selected by the flag ``flux_correction``:

* **off — calibrated simulator**: only the constants of :data:`CONSTANTS` are learned;
* **on — hybrid**: a small per-hour network, the same for every hour and station, also shifts the
  leaf temperature and scales the flux, within fixed limits. It reads the weather of the hour, the
  hour and the season, never the site. Its last layer starts at zero, so training starts from the
  physics.

Two choices keep the model trainable and interpretable:

* the wetness probability depends on the film **before** clamping
  (``gain · asinh((W_mid − threshold) / width)``, ``W_mid`` = film in the middle of the hour), so
  an hour wrongly simulated as dry or full still has a gradient;
* ``capacity`` is fixed: a thicker film drying faster gives almost the same durations, so capacity
  and conductance cannot both be identified from wetness.

Data encoding, hourly targets and prediction are those of
:class:`~leafwet.models.yanis_leafgru.LeafGRUModel`. Loss: L1 of the daily sum plus
``hourly_weight`` × cross-entropy of the hourly ``h``.
"""

import math
import os
import tempfile
from typing import Any, Self

import torch
from torch.nn import functional

from leafwet.data.bundle import DataBundle
from leafwet.data.engineered import KMH_PER_MS, MAX_RH
from leafwet.models.registry import register
from leafwet.models.yanis_bigru import HOURS
from leafwet.models.yanis_leafgru import VALID_CHANNEL, LeafGRUModel, saturation_pressure
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.utils.device import resolve_device
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "context_days": 2,
    "capacity": 0.2,
    "min_wind": 0.1,
    "max_cooling": 6.0,
    "max_heating": 15.0,
    "correction_size": 16,
    "max_shift": 2.0,
    "max_log_scale": 1.0,
    "hourly_weight": 1.0,
    "constants_learning_rate": 1e-2,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "clip_norm": 1.0,
    "batch_size": 512,
    "max_epochs": 60,
    "patience": 8,
    "device": "auto",
}
"""Default hyperparameters (overridden by ``configs/models/yanis_hybrid_sim.yaml``)."""

CORRECTION_FLAG = "flux_correction"
"""Flag adding the neural correction of the fluxes (hybrid version)."""

CONSTANTS = {
    "conductance": 0.42,
    "wind_exponent": 0.5,
    "cooling": 1.0,
    "heating": 1.0,
    "activity": 0.95,
    "dew_scale": 1.0,
    "threshold": 0.02,
    "width": 0.007,
    "gain": 1.5,
    "missing_rate": 0.28,
}
"""Learned constants and their starting values. The first six are physical (DEC-055 values: mm h⁻¹
kPa⁻¹ at 1 m/s, dimensionless for the others); ``threshold`` and ``width`` (mm) and ``gain`` turn
the film into a probability; ``missing_rate`` is the wetness of an hour without weather data."""

BOUNDS = {"wind_exponent": (0.0, 1.0), "activity": (0.8, 1.0), "missing_rate": (0.0, 1.0)}
"""Range of the bounded constants; the others are only positive."""

CORRECTION_CHANNELS = ("t", "u", "rr", "rg", "vt", "i5")
"""Hourly weather read by the correction network (standardised)."""

SEASON_COLUMNS = ("doy_sin", "doy_cos")
"""Daily inputs read by the correction network."""

EXTRA_CHANNELS = 3
"""Channels after the weather in the hourly tensor: missing share, hour sine and cosine."""


class CalibratedLeaf(torch.nn.Module):
    """Differentiable leaf water balance with learned constants and optional correction."""

    def __init__(
        self,
        channels: list[int],
        season: list[int],
        capacity: float,
        min_wind: float,
        max_cooling: float,
        max_heating: float,
        correction_size: int,
        max_shift: float,
        max_log_scale: float,
    ) -> None:
        """Build the model at its physical starting point.

        Args:
            channels: Positions, in the hourly tensor, of the inputs of the correction network.
            season: Positions, in the daily tensor, of :data:`SEASON_COLUMNS`.
            capacity: Largest film (mm), fixed.
            min_wind: Lowest wind used (m/s).
            max_cooling: Largest accepted ``t − i5`` (°C).
            max_heating: Largest accepted ``i5 − t`` (°C).
            correction_size: Hidden width of the correction network (0: no correction).
            max_shift: Largest correction of the leaf temperature (°C).
            max_log_scale: Largest absolute log of the flux multiplier.

        Raises:
            ValueError: If a limit has no physical meaning.
        """
        super().__init__()
        if capacity <= 0 or min_wind <= 0:
            raise ValueError("capacity and min_wind must be positive")
        if min(max_cooling, max_heating, max_shift, max_log_scale) < 0:
            raise ValueError("max_cooling, max_heating, max_shift and max_log_scale must be >= 0")
        self.channels, self.season = list(channels), list(season)
        self.capacity, self.min_wind = capacity, min_wind
        self.max_cooling, self.max_heating = max_cooling, max_heating
        self.max_shift, self.max_log_scale = max_shift, max_log_scale
        # raw = 0 is the starting value, so weight decay pulls each constant towards it.
        self.raw = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(torch.zeros(())) for name in CONSTANTS}
        )
        self.correction = None
        if correction_size > 0:
            self.correction = torch.nn.Sequential(
                torch.nn.Linear(len(self.channels) + len(self.season), correction_size),
                torch.nn.Tanh(),
                torch.nn.Linear(correction_size, correction_size),
                torch.nn.Tanh(),
                torch.nn.Linear(correction_size, 2),
            )
            torch.nn.init.zeros_(self.correction[-1].weight)
            torch.nn.init.zeros_(self.correction[-1].bias)

    def constant(self, name: str) -> torch.Tensor:
        """Current value of a learned constant.

        Args:
            name: Key of :data:`CONSTANTS`.

        Returns:
            Scalar tensor, within its bounds.
        """
        start, raw = CONSTANTS[name], self.raw[name]
        if name not in BOUNDS:
            return start * torch.exp(raw)
        low, high = BOUNDS[name]
        share = (start - low) / (high - low)
        return low + (high - low) * torch.sigmoid(raw + math.log(share / (1 - share)))

    def net_water(
        self, hourly: torch.Tensor, static: torch.Tensor, physics: torch.Tensor
    ) -> torch.Tensor:
        """Net water input of each hour (rain − flux).

        Args:
            hourly: Scaled hourly inputs ``(batch, hours, channels)``.
            static: Scaled daily inputs ``(batch, inputs)``.
            physics: Raw ``t``, ``u``, ``rr``, ``vt``, ``i5`` and validity ``(batch, hours, 6)``.

        Returns:
            ``(batch, hours)`` in mm, 0 in invalid hours.
        """
        air = physics[..., 0]
        humidity = physics[..., 1].clamp(0.0, MAX_RH) / MAX_RH
        rain = physics[..., 2].clamp(min=0.0)
        wind = (physics[..., 3] / KMH_PER_MS).clamp(min=self.min_wind)
        excess = (physics[..., 4] - air).clamp(-self.max_cooling, self.max_heating)
        leaf = (
            air
            + self.constant("cooling") * excess.clamp(max=0.0)
            + self.constant("heating") * excess.clamp(min=0.0)
        )
        scale: torch.Tensor | float = 1.0
        if self.correction is not None:
            season = static[:, self.season].unsqueeze(1).expand(-1, hourly.shape[1], -1)
            output = self.correction(torch.cat([hourly[..., self.channels], season], dim=2))
            leaf = leaf + self.max_shift * torch.tanh(output[..., 0])
            scale = torch.exp(self.max_log_scale * torch.tanh(output[..., 1]))
        gradient = self.constant("activity") * saturation_pressure(leaf)
        gradient = gradient - humidity * saturation_pressure(air)
        flux = self.constant("conductance") * wind ** self.constant("wind_exponent") * gradient
        flux = scale * torch.where(flux < 0, self.constant("dew_scale") * flux, flux)
        return torch.where(physics[..., VALID_CHANNEL] > 0.5, rain - flux, torch.zeros_like(rain))

    def forward(
        self, hourly: torch.Tensor, static: torch.Tensor, physics: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Simulate the leaf.

        Args:
            hourly: Scaled hourly inputs ``(batch, hours, channels)``.
            static: Scaled daily inputs ``(batch, inputs)``.
            physics: Raw physics inputs and validity flag ``(batch, hours, 6)``.

        Returns:
            ``(logits, daily, film)``: wetness logits of the last 24 hours ``(batch, 24)``, their
            summed probabilities ``(batch,)`` and the film after each hour ``(batch, hours)``.
        """
        net = self.net_water(hourly, static, physics)
        valid = physics[..., VALID_CHANNEL] > 0.5
        film = torch.zeros_like(net[:, 0])
        middles, films = [], []
        for gain, usable in zip(net.unbind(1), valid.unbind(1), strict=True):
            middles.append(film + gain / 2)
            film = torch.where(usable, (film + gain).clamp(0.0, self.capacity), 0.0)
            films.append(film)
        middle = torch.stack(middles[-HOURS:], dim=1)
        distance = (middle - self.constant("threshold")) / self.constant("width")
        logits = self.constant("gain") * torch.asinh(distance)
        logits = torch.where(valid[:, -HOURS:], logits, torch.logit(self.constant("missing_rate")))
        return logits, torch.sigmoid(logits).sum(dim=1), torch.stack(films, dim=1)


@register("yanis_hybrid_sim")
class HybridSimulatorModel(LeafGRUModel):
    """Calibrated leaf simulator, with or without the neural correction of its fluxes."""

    def _param(self, key: str) -> Any:
        """Read a hyperparameter, falling back to :data:`DEFAULTS`.

        Args:
            key: Parameter name.

        Returns:
            Its value.
        """
        return self.params.get(key, DEFAULTS[key])

    def _build(self) -> CalibratedLeaf:
        """Build the untrained model (the input names must be known).

        Returns:
            The module, on the CPU.
        """
        n_weather = len(self.hourly_names_)
        channels = [self.hourly_names_.index(name) for name in CORRECTION_CHANNELS]
        channels += range(n_weather, n_weather + EXTRA_CHANNELS)
        corrected = self.flags.get(CORRECTION_FLAG, True)
        return CalibratedLeaf(
            channels,
            [self.static_names_.index(name) for name in SEASON_COLUMNS],
            correction_size=int(self._param("correction_size")) if corrected else 0,
            **{
                name: float(self._param(name))
                for name in (
                    "capacity", "min_wind", "max_cooling", "max_heating", "max_shift",
                    "max_log_scale",
                )
            },
        )  # fmt: skip

    def constants(self) -> dict[str, float]:
        """Values of the constants of the fitted simulator.

        Returns:
            Name → value, in the units of :data:`CONSTANTS`.
        """
        return {name: self.net_.constant(name).item() for name in CONSTANTS}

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
        inputs = self._prepare(train, learn=True)
        rows, daily_target = self._known_days(train)
        hourly_target = self._hourly_target(train)
        if valid is not None:
            valid_inputs = self._prepare(valid)
            valid_rows, valid_target = self._known_days(valid)

        self.n_channels_, self.n_static_ = inputs[0].shape[2], inputs[2].shape[1]
        self.net_ = self._build().to(self.device_)
        groups = [
            {
                "params": list(self.net_.raw.parameters()),
                "lr": float(self._param("constants_learning_rate")),
            }
        ]
        if self.net_.correction is not None:
            groups.append({"params": list(self.net_.correction.parameters())})
        optimizer = torch.optim.AdamW(
            groups,
            lr=float(self._param("learning_rate")),
            weight_decay=float(self._param("weight_decay")),
        )
        batch_size = int(self._param("batch_size"))
        hourly_weight = float(self._param("hourly_weight"))
        clip_norm = float(self._param("clip_norm"))
        last_loss = {"value": float("inf")}

        def batch_loss(batch: torch.Tensor) -> torch.Tensor:
            """L1 daily loss plus the masked hourly cross-entropy.

            Args:
                batch: Positions of the daily rows.

            Returns:
                Scalar loss.
            """
            logits, daily, _ = self._forward(inputs, batch)
            loss = functional.l1_loss(daily, daily_target[batch])
            if hourly_weight > 0:
                target = hourly_target[batch]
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
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), clip_norm)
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
        logger.info("calibrated constants %s", self.constants())
        return self

    def fit_info(self) -> dict[str, Any]:
        """Report the best epoch and the calibrated constants (columns of ``history.csv``).

        Returns:
            ``best_epoch``, ``epochs_run`` and one ``const_<name>`` per constant.
        """
        constants = {f"const_{name}": value for name, value in self.constants().items()}
        return {**super().fit_info(), **constants}
