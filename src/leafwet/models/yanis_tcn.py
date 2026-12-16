"""Family E: dilated temporal convolutional network over the hourly window (DEC-057).

One sample is a station-day D: the hourly window of ``window_hours`` before D plus the 24
hours of D, with a context vector (the shared sequence pipeline of
:mod:`leafwet.models.sequence_base`). The encoder is a stack of residual blocks of two
weight-normalised 1D convolutions whose dilation doubles at every layer. With the default 5
blocks and kernel size 3 the receptive field is 125 h, covering the default 96-step window
(72 h look-back + 24 h of D).

Each hour of D gets a wetness logit → sigmoid fraction, and ``dh`` is the sum of the 24
fractions. With ``causal: true`` (default) each output hour only reads current and earlier
hours of the window; ``causal: false`` uses symmetric padding so it also reads later hours
of the window. The task is nowcasting, so both are valid inputs; the causal variant matches
the physical direction of wetness formation. Training, loss and prediction are shared:
:mod:`leafwet.models.sequence_base`.
"""

import math
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from leafwet.models.registry import register
from leafwet.models.sequence_base import COMMON_DEFAULTS, SequenceModel

TCN_DEFAULTS: dict[str, Any] = {
    **COMMON_DEFAULTS,
    "hidden_size": 64,
    "num_layers": 5,
    "kernel_size": 3,
    "causal": True,
}
"""Defaults of the TCN (5 residual blocks × 2 convs cover the 72 h look-back window)."""


def receptive_field(kernel_size: int, num_layers: int) -> int:
    """Input hours visible to one output of the TCN encoder.

    Each layer contributes two dilated convolutions of ``kernel_size`` at dilation
    ``2 ** layer``; one convolution adds ``(kernel_size - 1) * dilation`` inputs.

    Args:
        kernel_size: Convolution kernel size; must be positive.
        num_layers: Number of residual blocks; must be non-negative.

    Returns:
        Receptive field in hours.

    Raises:
        ValueError: If ``kernel_size`` or ``num_layers`` is out of range.
    """
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
    if num_layers < 0:
        raise ValueError(f"num_layers must be >= 0, got {num_layers}")
    return 1 + 2 * (kernel_size - 1) * (2**num_layers - 1)


class WeightNormConv1d(nn.Module):
    """1D convolution with manual weight normalisation.

    The weight is reparameterised as ``g * v / ||v||`` per output channel. This is implemented
    without :mod:`torch.nn.utils.parametrizations`, whose modules refuse :func:`pickle.dumps`
    (needed by the cost contract and model persistence).
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        """Build the convolution.

        Args:
            channels: Input and output channels.
            kernel_size: Convolution kernel size.
            dilation: Convolution dilation.
        """
        super().__init__()
        self.dilation = dilation
        self.weight_v = nn.Parameter(torch.empty(channels, channels, kernel_size))
        self.weight_g = nn.Parameter(torch.ones(channels, 1, 1))
        self.bias = nn.Parameter(torch.empty(channels))
        nn.init.kaiming_uniform_(self.weight_v, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(channels * kernel_size)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Convolve with the normalised weight.

        Args:
            values: ``(batch, channels, hours)`` input.

        Returns:
            Convolved tensor.
        """
        norm = self.weight_v.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-12)
        weight = self.weight_g * self.weight_v / norm
        return functional.conv1d(values, weight, self.bias, dilation=self.dilation)


class TemporalBlock(nn.Module):
    """Two dilated weight-normalised convolutions with a residual connection."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
        causal: bool,
    ) -> None:
        """Build the block.

        Args:
            channels: Input and output channels.
            kernel_size: Convolution kernel size.
            dilation: Dilation of both convolutions.
            dropout: Dropout probability after each convolution.
            causal: Whether convolutions only read current and earlier hours.

        Raises:
            ValueError: If symmetric padding is requested with an even kernel size.
        """
        super().__init__()
        if not causal and kernel_size % 2 == 0:
            raise ValueError("a non-causal TCN requires an odd kernel_size")
        self.causal = causal
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = WeightNormConv1d(channels, kernel_size, dilation)
        self.conv2 = WeightNormConv1d(channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)

    def _pad(self, values: torch.Tensor) -> torch.Tensor:
        """Pad the time axis for one convolution.

        Args:
            values: ``(batch, channels, hours)`` tensor.

        Returns:
            Padded tensor whose convolution has the original length.
        """
        if self.causal:
            return functional.pad(values, (self.padding, 0))
        left = self.padding // 2
        return functional.pad(values, (left, self.padding - left))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Run the residual block.

        Args:
            values: ``(batch, channels, hours)`` input.

        Returns:
            ``(batch, channels, hours)`` output.
        """
        residual = values
        out = self.conv1(self._pad(values))
        out = self.dropout(functional.relu(out))
        out = self.conv2(self._pad(out))
        out = self.dropout(functional.relu(out))
        return functional.relu(out + residual)


class TCNEncoder(nn.Module):
    """Stack of dilated residual blocks mapping ``[B, L, hidden]`` to ``[B, L, hidden]``."""

    def __init__(
        self,
        hidden: int,
        num_layers: int,
        kernel_size: int,
        dropout: float,
        causal: bool,
    ) -> None:
        """Build the encoder.

        Args:
            hidden: Number of input and output channels.
            num_layers: Number of residual blocks (dilations 1, 2, 4, ...).
            kernel_size: Convolution kernel size.
            dropout: Dropout probability inside the blocks.
            causal: Whether convolutions only read current and earlier hours.

        Raises:
            ValueError: If symmetric padding is requested with an even kernel size.
        """
        super().__init__()
        if not causal and kernel_size % 2 == 0:
            raise ValueError("a non-causal TCN requires an odd kernel_size")
        self.receptive_field = receptive_field(kernel_size, num_layers)
        self.blocks = nn.ModuleList(
            [
                TemporalBlock(hidden, kernel_size, 2**layer, dropout, causal)
                for layer in range(num_layers)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode a batch of sequences.

        Args:
            inputs: ``[B, L, hidden]``.

        Returns:
            ``[B, L, hidden]``.
        """
        values = inputs.transpose(1, 2)
        for block in self.blocks:
            values = block(values)
        return values.transpose(1, 2)


@register("yanis_tcn")
class TCNModel(SequenceModel):
    """Dilated temporal convolutional network summed to the daily wetness duration."""

    DEFAULTS: ClassVar[dict[str, Any]] = TCN_DEFAULTS

    def build_encoder(self, hidden: int, length: int) -> tuple[nn.Module, int]:
        """Build the dilated convolutional encoder.

        Args:
            hidden: Width of the projected inputs.
            length: Window length in hours (covered by the default receptive field).

        Returns:
            The encoder and its output width (hidden).

        Raises:
            ValueError: If ``causal`` is not a boolean.
        """
        causal = self._param("causal")
        if not isinstance(causal, bool):
            raise ValueError(f"causal must be a boolean, got {causal!r}")
        encoder = TCNEncoder(
            hidden=hidden,
            num_layers=int(self._param("num_layers")),
            kernel_size=int(self._param("kernel_size")),
            dropout=float(self._param("dropout")),
            causal=causal,
        )
        return encoder, hidden
