"""Bidirectional GRU on hourly weather and the leaf wetness simulator (family E, DEC-044).

For each station-day D the network reads the hours of the ``context_days`` days before D and the 24
hours of D, and predicts the wet fraction of each hour of D; ``dh`` is their sum. Reading the
sequence in both directions is allowed because the task is nowcasting: the weather of the whole
day is known.

Inputs:

* **hourly**: every hourly weather variable (:data:`HOURLY_INPUTS`), the hour of the day (sine,
  cosine), the share of missing inputs (the mask of D-coverage) and, with the flag ``simulator``,
  the film, flux and wet fraction simulated by :mod:`leafwet.data.simulation`;
* **daily** (flag ``daily_context``): every daily input, the site, the season, with the encodings
  of DEC-043 (cyclic times and wind direction, ``irrx`` = 0 → no rain) and missing indicators.

Medians, means and standard deviations are learned in ``fit`` from the training bundle. The loss is
the L1 error of the daily sum (the metric) plus ``hourly_weight`` × the cross-entropy of the hourly
wetness ``h`` (DEC-035). ``h`` is only a training target, never an input.

Missing hours and days (gaps, first day of a year block) are imputed and masked, so a prediction is
always finite.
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
    HOUR_COLUMN,
    HOURLY_TARGET,
    STATION_COLUMN,
)
from leafwet.data.engineered import DAYS_PER_YEAR, day_length
from leafwet.data.features import daily_features
from leafwet.data.simulation import simulate_hourly
from leafwet.models.base import BaseModel
from leafwet.models.registry import register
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
"""Default hyperparameters (overridden by ``configs/models/yanis_bigru.yaml``)."""

SIMULATOR_FLAG = "simulator"
"""Flag adding the LW, net flux and wet fraction simulated by the SMLW model (docs/sim.md)."""

DAILY_CONTEXT_FLAG = "daily_context"
"""Flag adding the daily inputs, site and season."""

HOURS = 24
"""Hours of a day."""

HOURLY_INPUTS = ("t", "u", "u8", "u9", "rr", "rg", "par_h", "vx", "vt", "i5")
"""Hourly weather inputs (DATA_DICTIONARY); a column absent from the data is imputed."""

SIMULATOR_INPUTS = ("sim_water", "sim_flux", "sim_wet")
"""Hourly outputs of the simulator used as inputs."""

RAIN_COLUMNS = ("rr", "rrx")
"""Skewed rain inputs, transformed with ``log1p`` (DEC-044)."""

CYCLIC_PERIODS = {
    "itn": 24.0, "itx": 24.0, "iun": 24.0, "iux": 24.0, "ivx": 24.0, "irrx": 24.0, "gvx": 360.0,
}  # fmt: skip
"""Daily inputs encoded as sine and cosine (DEC-043): column → period."""

RAIN_TIME_COLUMN = "irrx"
"""Time of the strongest rain; 0 means a day without rain."""

MIN_STD = 1e-6
"""Floor of the standard deviations (constant inputs)."""

PREDICT_BATCH = 4096
"""Station-days per batch without gradients."""

KEYS = [STATION_COLUMN, DATE_COLUMN]
"""Station-day key."""


def _cyclic(values: pd.Series, period: float, name: str) -> pd.DataFrame:
    """Sine and cosine of a cyclic variable.

    Args:
        values: Values.
        period: Period, in the unit of the values.
        name: Prefix of the two columns.

    Returns:
        ``<name>_sin`` and ``<name>_cos``.
    """
    angle = 2 * np.pi * values / period
    return pd.DataFrame({f"{name}_sin": np.sin(angle), f"{name}_cos": np.cos(angle)})


def static_inputs(bundle: DataBundle) -> pd.DataFrame:
    """Daily inputs, site and season of each station-day, encoded for a network.

    Args:
        bundle: Data to describe (``dh`` is never read).

    Returns:
        Frame aligned with ``bundle.daily`` (fresh index), before imputation and scaling.
    """
    frame = daily_features(bundle)
    parts = []
    for column, period in CYCLIC_PERIODS.items():
        if column not in frame:
            continue
        values = frame.pop(column)
        if column == RAIN_TIME_COLUMN:
            parts.append((values == 0).astype(float).where(values.notna()).rename("no_rain"))
            values = values.where(values != 0)
        parts.append(_cyclic(values, period, column))
    for column in RAIN_COLUMNS:
        if column in frame:
            frame[column] = np.log1p(frame[column].clip(lower=0.0))
    day_of_year = bundle.daily[DATE_COLUMN].dt.day_of_year.reset_index(drop=True)
    parts.append(_cyclic(day_of_year, DAYS_PER_YEAR, "doy"))
    length = day_length(frame["latitude"].to_numpy(), day_of_year.to_numpy())
    return pd.concat([frame, *parts], axis=1).assign(day_length=length)


def hourly_inputs(bundle: DataBundle, simulator: bool) -> pd.DataFrame:
    """Hourly inputs, aligned with ``bundle.hourly``, before imputation and scaling.

    Args:
        bundle: Data to describe (``h`` is never read).
        simulator: Whether to add :data:`SIMULATOR_INPUTS`.

    Returns:
        One column per variable.
    """
    frame = bundle.hourly.reindex(columns=list(HOURLY_INPUTS)).astype(float)
    for column in RAIN_COLUMNS:
        if column in frame:
            frame[column] = np.log1p(frame[column].clip(lower=0.0))
    if simulator:
        frame = frame.join(simulate_hourly(bundle.hourly)[list(SIMULATOR_INPUTS)])
    return frame


class BiGRUNetwork(torch.nn.Module):
    """Bidirectional GRU giving one wetness logit per hour of the predicted day."""

    def __init__(
        self,
        n_hourly: int,
        n_static: int,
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
            hidden_size: GRU units per direction.
            num_layers: GRU layers.
            static_size: Width of the daily branch.
            head_size: Hidden width of the hourly output head.
            dropout: Dropout probability (between GRU layers, daily branch and head).
        """
        super().__init__()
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
        """Wetness logits of the last 24 hours of the sequence.

        Args:
            hourly: ``(batch, hours, channels)``.
            static: ``(batch, daily inputs)``.

        Returns:
            ``(batch, 24)`` logits.
        """
        states = self.gru(hourly)[0][:, -HOURS:]
        if self.static is not None:
            context = self.static(static).unsqueeze(1).expand(-1, HOURS, -1)
            states = torch.cat([states, context], dim=2)
        return self.head(states).squeeze(2)


class _CostProbe(torch.nn.Module):
    """Network seen as a function of its hourly input only, for the FLOP counter."""

    def __init__(self, network: BiGRUNetwork, n_static: int) -> None:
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
            The logits.
        """
        return self.network(hourly, hourly.new_zeros(len(hourly), self.n_static))


@register("yanis_bigru")
class BiGRUModel(BaseModel):
    """Bidirectional GRU trained on the daily sum and on the hourly wetness."""

    def _param(self, key: str) -> Any:
        """Read a hyperparameter, falling back to :data:`DEFAULTS`.

        Args:
            key: Parameter name.

        Returns:
            Its value.
        """
        return self.params.get(key, DEFAULTS[key])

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turn the inputs of a bundle into tensors.

        The hours are stored once per station-day; a sequence is a row of day positions, so the
        overlapping windows do not multiply the memory.

        Args:
            bundle: Data.
            hourly: Its hourly inputs.
            static: Its daily inputs.

        Returns:
            ``(days, windows, static)``: hours of each stored day ``(days + 1, 24, channels)``,
            whose last row is an entirely missing day; stored-day positions of each sequence
            ``(daily rows, context_days + 1)``; daily inputs ``(daily rows, inputs)``.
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

    def _logits(self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
        """Run the network on some daily rows.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            ``(rows, 24)`` logits.
        """
        days, windows, static = inputs
        return self.net_(days[windows[rows]].flatten(1, 2), static[rows])

    def _daily(self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
        """Predicted ``dh`` of some daily rows, batch by batch.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            One value in [0, 24] per row.
        """
        batches = torch.split(rows, PREDICT_BATCH)
        return torch.cat([self._logits(inputs, b).sigmoid().sum(dim=1) for b in batches])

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
        inputs = self._prepare(train, learn=True)
        rows, daily_target = self._known_days(train)
        hourly_target = self._hourly_target(train)
        if valid is not None:
            valid_inputs = self._prepare(valid)
            valid_rows, valid_target = self._known_days(valid)

        self.n_channels_, self.n_static_ = inputs[0].shape[2], inputs[2].shape[1]
        self.net_ = BiGRUNetwork(
            self.n_channels_,
            self.n_static_,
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
            """L1 loss of the daily sum plus the weighted hourly cross-entropy.

            Args:
                batch: Positions of the daily rows.

            Returns:
                Scalar loss.
            """
            logits = self._logits(inputs, batch)
            loss = functional.l1_loss(logits.sigmoid().sum(dim=1), daily_target[batch])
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
        hours = HOURS * (int(self._param("context_days")) + 1)
        probe = _CostProbe(self.net_, self.n_static_).cpu()
        flops = flops_per_sample(probe, torch.zeros(1, hours, self.n_channels_))
        self.net_.to(self.device_)
        return {"n_parameters": count_parameters(self.net_), "flops_per_sample": flops}
