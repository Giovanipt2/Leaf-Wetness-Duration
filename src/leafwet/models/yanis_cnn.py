"""CNN backbones compared with Dhruv's TCN under the same protocol.

Everything except the tested part (inputs, scaling, losses, heads, optimiser, early stopping) is
inherited from :mod:`leafwet.models.dhruv_tcn`, so each experiment changes one thing. The
parameter ``backbone`` selects the stack of residual blocks placed after the multi-scale stem:

* ``tcn``: the dilated blocks of the reference (identical network);
* ``resnet``: plain (non-dilated) ResNet-1D blocks of three convolutions;
* ``inception``: InceptionTime-style blocks (parallel short, medium and long kernels + pooling).

With ``gru_hidden`` > 0, a bidirectional GRU block follows the residual blocks: the convolutions
detect local events (rain, humidity jumps) and the GRU carries the state of the leaf over time.

Every convolution is non-causal, as in the reference: the weather of the whole day is known. Each
block keeps one output per hour and receives the same FiLM conditioning (site and season).

The flag ``net_radiation`` adds one hourly input: net radiation estimated with FAO-56 (Allen et
al., 1998, Eqs. 21, 25, 35, 37–40). At night it is the radiative cooling that produces dew.

The flag ``simulator`` adds the hourly outputs of the leaf wetness simulator
(:mod:`leafwet.data.simulation`): simulated water, flux and wet fraction.
"""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DATE_COLUMN, STATION_COLUMN
from leafwet.data.engineered import DAYS_PER_YEAR
from leafwet.data.simulation import simulate_hourly
from leafwet.models.dhruv_tcn import TCNModel, TCNNet, _group_norm
from leafwet.models.registry import register

BACKBONES = ("tcn", "resnet", "inception")
"""Supported backbones."""

BACKBONE_DEFAULTS: dict[str, Any] = {
    "backbone": "tcn",
    "n_blocks": 4,
    "block_kernels": [7, 5, 3],
    "gru_hidden": 0,
}
"""Defaults; ``n_blocks`` and ``block_kernels`` are not used by ``tcn`` (see ``dilations``)."""

NET_RADIATION_FLAG = "net_radiation"
"""Flag adding the estimated net radiation."""

NET_RADIATION_COLUMN = "phys_net_rad"
"""Name of the net radiation channel (W/m²)."""

SIMULATOR_FLAG = "simulator"
"""Flag adding the outputs of the leaf wetness simulator."""

SIMULATOR_COLUMNS = ("sim_water", "sim_flux", "sim_wet")
"""Simulator outputs used as hourly inputs (the same as in ``yanis_bigru``)."""

JCM2_PER_HOUR_TO_WM2 = 1e4 / 3600
"""J/cm² accumulated over one hour → mean W/m²."""

JCM2_TO_MJM2 = 0.01
"""J/cm² → MJ/m²."""

STEFAN_BOLTZMANN = 5.670374e-8
"""Stefan–Boltzmann constant (W m⁻² K⁻⁴)."""

SOLAR_CONSTANT = 0.0820
"""Solar constant (MJ m⁻² min⁻¹, FAO-56)."""

ALBEDO = 0.23
"""Albedo of the FAO-56 reference grass."""

NEUTRAL_CLEARNESS = 0.65
"""Relative shortwave radiation used when the day's radiation is incomplete."""

CLEARNESS_BOUNDS = (0.3, 1.0)
"""Bounds of the relative shortwave radiation (FAO-56)."""

MIN_CLEAR_SKY = 0.5
"""Clear-sky radiation (MJ m⁻² day⁻¹) below which the ratio is not meaningful."""


def receptive_field(
    backbone: str, kernel_size: int, dilations: list[int], n_blocks: int, block_kernels: list[int]
) -> int:
    """Hours reached by the convolutions around one output hour, stem included.

    Args:
        backbone: One of :data:`BACKBONES`.
        kernel_size: Kernel of the dilated blocks (``tcn``).
        dilations: Dilations of the dilated blocks (``tcn``).
        n_blocks: Number of blocks (``resnet``, ``inception``).
        block_kernels: Kernels of a block.

    Returns:
        The receptive field in hours (before cropping by the input window).
    """
    stem = 15
    if backbone == "tcn":
        return stem + sum(2 * (kernel_size - 1) * dilation for dilation in dilations)
    if backbone == "resnet":
        return stem + n_blocks * sum(kernel - 1 for kernel in block_kernels)
    return stem + n_blocks * (max(block_kernels) - 1)


def clear_sky_radiation(
    latitude: np.ndarray, altitude: np.ndarray, day_of_year: np.ndarray
) -> np.ndarray:
    """Daily clear-sky shortwave radiation (FAO-56 Eqs. 21–25 and 37).

    Args:
        latitude: Degrees.
        altitude: Metres.
        day_of_year: 1–366.

    Returns:
        MJ m⁻² day⁻¹.
    """
    phi = np.radians(latitude)
    angle = 2 * np.pi * day_of_year / DAYS_PER_YEAR
    distance = 1 + 0.033 * np.cos(angle)
    declination = 0.409 * np.sin(angle - 1.39)
    sunset = np.arccos(np.clip(-np.tan(phi) * np.tan(declination), -1.0, 1.0))
    extraterrestrial = (
        (24 * 60 / np.pi)
        * SOLAR_CONSTANT
        * distance
        * (
            sunset * np.sin(phi) * np.sin(declination)
            + np.cos(phi) * np.cos(declination) * np.sin(sunset)
        )
    )
    return (0.75 + 2e-5 * altitude) * extraterrestrial


def net_radiation(hourly: pd.DataFrame, stations: pd.DataFrame) -> np.ndarray:
    """Hourly net radiation estimated with FAO-56, positive towards the surface.

    The cloudiness of a day is its measured over clear-sky radiation, also used for its night.

    Args:
        hourly: Hourly inputs (``t`` °C, ``u`` %, ``rg`` J/cm²) with the station and date.
        stations: Stations with ``latitude`` and ``altitude``.

    Returns:
        W/m², NaN where an hourly input is missing.
    """
    site = stations.set_index(STATION_COLUMN)
    ids = hourly[STATION_COLUMN]
    clear_sky = clear_sky_radiation(
        ids.map(site["latitude"]).to_numpy(dtype=float),
        ids.map(site["altitude"]).to_numpy(dtype=float),
        pd.to_datetime(hourly[DATE_COLUMN]).dt.day_of_year.to_numpy(dtype=float),
    )
    measured = hourly.groupby([STATION_COLUMN, DATE_COLUMN])["rg"].transform(
        lambda values: values.sum(min_count=24)
    )
    ratio = measured.to_numpy(dtype=float) * JCM2_TO_MJM2 / np.maximum(clear_sky, MIN_CLEAR_SKY)
    clearness = np.clip(np.where(np.isfinite(ratio), ratio, NEUTRAL_CLEARNESS), *CLEARNESS_BOUNDS)

    temperature = hourly["t"].to_numpy(dtype=float)
    saturation = 0.6108 * np.exp(17.27 * temperature / (temperature + 237.3))
    vapour = saturation * np.clip(hourly["u"].to_numpy(dtype=float), 0.0, 100.0) / 100
    emitted = STEFAN_BOLTZMANN * (temperature + 273.16) ** 4
    longwave_loss = emitted * (0.34 - 0.14 * np.sqrt(vapour)) * (1.35 * clearness - 0.35)
    shortwave = (1 - ALBEDO) * hourly["rg"].to_numpy(dtype=float) * JCM2_PER_HOUR_TO_WM2
    return shortwave - longwave_loss


class _FiLM(nn.Module):
    """FiLM conditioning starting at the identity, as in the reference blocks."""

    def __init__(self, cond_dim: int, channels: int) -> None:
        """Create the modulation layer.

        Args:
            cond_dim: Size of the condition (site and season).
            channels: Channels to modulate.
        """
        super().__init__()
        self.linear = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Scale and shift every channel.

        Args:
            x: ``(batch, channels, hours)``.
            cond: ``(batch, cond_dim)``.

        Returns:
            Tensor of the shape of ``x``.
        """
        gamma, beta = self.linear(cond).chunk(2, dim=-1)
        return (1.0 + torch.tanh(gamma).unsqueeze(-1)) * x + beta.unsqueeze(-1)


class ResNetBlock(nn.Module):
    """ResNet-1D block: one convolution per kernel, then the residual connection."""

    def __init__(self, channels: int, cond_dim: int, kernels: list[int], dropout: float) -> None:
        """Create the block.

        Args:
            channels: Input and output channels.
            cond_dim: Size of the FiLM condition.
            kernels: Odd kernel sizes, applied in sequence.
            dropout: Channel dropout probability.
        """
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2) for kernel in kernels
        )
        self.norms = nn.ModuleList(_group_norm(channels) for _ in kernels)
        self.film = _FiLM(cond_dim, channels)
        self.drop = nn.Dropout1d(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: ``(batch, channels, hours)``.
            cond: ``(batch, cond_dim)``.

        Returns:
            Tensor of the shape of ``x``.
        """
        h = x
        for index, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            h = norm(conv(h))
            if index == 0:
                h = self.film(h, cond)
            h = self.drop(functional.gelu(h))
        return x + h


class InceptionBlock(nn.Module):
    """InceptionTime module (bottleneck, parallel kernels, pooling branch) with a residual."""

    def __init__(self, channels: int, cond_dim: int, kernels: list[int], dropout: float) -> None:
        """Create the block.

        Args:
            channels: Input and output channels, divisible by the number of branches.
            cond_dim: Size of the FiLM condition.
            kernels: Odd kernel sizes of the parallel convolutions.
            dropout: Channel dropout probability.

        Raises:
            ValueError: If ``channels`` is not divisible by the number of branches.
        """
        super().__init__()
        branches = len(kernels) + 1
        if channels % branches:
            raise ValueError(f"{channels} channels cannot be split into {branches} branches")
        width = channels // branches
        self.bottleneck = nn.Conv1d(channels, width, 1, bias=False)
        self.convs = nn.ModuleList(
            nn.Conv1d(width, width, kernel, padding=kernel // 2, bias=False) for kernel in kernels
        )
        self.pool = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(channels, width, 1, bias=False)
        )
        self.norm = _group_norm(channels)
        self.film = _FiLM(cond_dim, channels)
        self.drop = nn.Dropout1d(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: ``(batch, channels, hours)``.
            cond: ``(batch, cond_dim)``.

        Returns:
            Tensor of the shape of ``x``.
        """
        narrow = self.bottleneck(x)
        h = torch.cat([*(conv(narrow) for conv in self.convs), self.pool(x)], dim=1)
        return x + self.drop(functional.gelu(self.film(self.norm(h), cond)))


class GRUBlock(nn.Module):
    """Bidirectional GRU over the hours, with a residual connection."""

    def __init__(self, channels: int, cond_dim: int, hidden: int, dropout: float) -> None:
        """Create the block.

        Args:
            channels: Input and output channels.
            cond_dim: Size of the FiLM condition.
            hidden: GRU units per direction.
            dropout: Channel dropout probability.
        """
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Conv1d(2 * hidden, channels, 1)
        self.norm = _group_norm(channels)
        self.film = _FiLM(cond_dim, channels)
        self.drop = nn.Dropout1d(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: ``(batch, channels, hours)``.
            cond: ``(batch, cond_dim)``.

        Returns:
            Tensor of the shape of ``x``.
        """
        states = self.gru(x.transpose(1, 2))[0].transpose(1, 2)
        h = self.film(self.norm(self.proj(states)), cond)
        return x + self.drop(functional.gelu(h))


class CNNNet(TCNNet):
    """Reference network whose residual blocks can be replaced."""

    def __init__(
        self,
        backbone: str,
        n_blocks: int,
        block_kernels: list[int],
        gru_hidden: int = 0,
        **kwargs: Any,
    ) -> None:
        """Build the reference network, then swap its blocks.

        Args:
            backbone: One of :data:`BACKBONES`.
            n_blocks: Number of blocks (``resnet``, ``inception``).
            block_kernels: Odd kernels of a block (``resnet``, ``inception``).
            gru_hidden: Units per direction of the final GRU block; 0 for none.
            **kwargs: Arguments of :class:`~leafwet.models.dhruv_tcn.TCNNet`.

        Raises:
            ValueError: If the backbone is unknown or a kernel is even.
        """
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")
        if any(kernel % 2 == 0 for kernel in block_kernels):
            raise ValueError(f"block_kernels must be odd, got {block_kernels}")
        super().__init__(**kwargs)
        sizes = (kwargs["hidden_channels"], kwargs["cond_dim"])
        if backbone != "tcn":
            block = ResNetBlock if backbone == "resnet" else InceptionBlock
            self.blocks = nn.ModuleList(
                block(*sizes, block_kernels, kwargs["dropout"]) for _ in range(n_blocks)
            )
        if gru_hidden:
            self.blocks.append(GRUBlock(*sizes, gru_hidden, kwargs["dropout"]))


@register("yanis_cnn")
class CNNModel(TCNModel):
    """Dhruv's TCN pipeline with a configurable backbone and an optional net radiation input."""

    def _net_class(self) -> Callable[..., TCNNet]:
        """Network constructor with the configured backbone.

        Returns:
            :class:`CNNNet` with its backbone arguments set.
        """
        options = {key: self.params.get(key, value) for key, value in BACKBONE_DEFAULTS.items()}
        return functools.partial(CNNNet, **options)

    def _raw_arrays(self, bundle: DataBundle, hourly_raw_cols: list[str] | None = None) -> Any:
        """Remember the stations (the net radiation needs the site), then build the arrays.

        Args:
            bundle: Data.
            hourly_raw_cols: Hourly columns learned in ``fit``.

        Returns:
            The arrays of the reference model.
        """
        self._stations = bundle.stations
        return super()._raw_arrays(bundle, hourly_raw_cols)

    def _build_hourly_feature_table(
        self, hourly: pd.DataFrame, raw_cols: list[str]
    ) -> tuple[pd.DataFrame, list[str]]:
        """Reference hourly inputs, plus the net radiation and the simulator when their flag is on.

        Args:
            hourly: Hourly data.
            raw_cols: Hourly columns used.

        Returns:
            ``(table, column names)``.
        """
        table, _ = super()._build_hourly_feature_table(hourly, raw_cols)
        if self.flags.get(NET_RADIATION_FLAG, False) and {"t", "u", "rg"} <= set(raw_cols):
            table[NET_RADIATION_COLUMN] = net_radiation(hourly, self._stations).astype(np.float32)
        if self.flags.get(SIMULATOR_FLAG, False):
            simulated = simulate_hourly(hourly)
            for column in SIMULATOR_COLUMNS:
                table[column] = simulated[column].to_numpy(dtype=np.float32)
        return table, list(table.columns)
