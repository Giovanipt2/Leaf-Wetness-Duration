"""1D U-Net (Ronneberger et al., 2015; U-Time for time series, Perslev et al., 2019).

Deciding whether each hour is wet or dry is a segmentation of the sequence, the task U-Nets are
made for. The encoder halves the number of hours at each level (48 → 24 → 12 → 6), so the deepest
level describes the whole window; the decoder goes back to 48 hours and, at each level, reuses the
details kept by the encoder (skip connections).

Every level is one residual convolution block of Dhruv's TCN, without dilation: the pooling
enlarges the context instead. Inputs, output heads, losses and training are those of
:mod:`leafwet.models.dhruv_tcn`.
"""

import functools
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional

from leafwet.models.dhruv_tcn import DilatedFiLMBlock, TCNModel, TCNNet
from leafwet.models.registry import register

DEFAULT_LEVELS = 3
"""Default number of times the sequence is halved."""


class UNetBlock(nn.Module):
    """Encoder and decoder over the hours, keeping the shape of the input."""

    def __init__(
        self, channels: int, cond_dim: int, kernel_size: int, levels: int, dropout: float
    ) -> None:
        """Create the levels.

        Args:
            channels: Channels at every level.
            cond_dim: Size of the site and season condition.
            kernel_size: Odd kernel size.
            levels: Number of times the sequence is halved.
            dropout: Channel dropout probability.

        Raises:
            ValueError: If ``levels`` is not positive.
        """
        super().__init__()
        if levels < 1:
            raise ValueError(f"levels must be at least 1, got {levels}")

        def block() -> DilatedFiLMBlock:
            """One residual convolution block.

            Returns:
                The block, without dilation.
            """
            return DilatedFiLMBlock(channels, cond_dim, kernel_size, 1, dropout)

        self.encoder = nn.ModuleList(block() for _ in range(levels))
        self.bottom = block()
        self.merge = nn.ModuleList(nn.Conv1d(2 * channels, channels, 1) for _ in range(levels))
        self.decoder = nn.ModuleList(block() for _ in range(levels))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Compress the sequence, then restore it.

        Args:
            x: ``(batch, channels, hours)``.
            cond: ``(batch, cond_dim)``.

        Returns:
            Tensor of the shape of ``x``.
        """
        details = []
        for block in self.encoder:
            x = block(x, cond)
            details.append(x)
            x = functional.max_pool1d(x, 2, ceil_mode=True)
        x = self.bottom(x, cond)
        for merge, block in zip(self.merge, self.decoder, strict=True):
            detail = details.pop()
            x = functional.interpolate(x, size=detail.shape[-1], mode="nearest")
            x = block(merge(torch.cat([x, detail], dim=1)), cond)
        return x


class UNetNet(TCNNet):
    """Stem and output heads of the reference network around a U-Net."""

    def __init__(self, levels: int, **kwargs: Any) -> None:
        """Build the reference network, then replace its dilated blocks.

        Args:
            levels: Number of times the sequence is halved.
            **kwargs: Arguments of :class:`~leafwet.models.dhruv_tcn.TCNNet`.
        """
        super().__init__(**kwargs)
        self.blocks = nn.ModuleList(
            [
                UNetBlock(
                    kwargs["hidden_channels"],
                    kwargs["cond_dim"],
                    kwargs["kernel_size"],
                    levels,
                    kwargs["dropout"],
                )
            ]
        )


@register("yanis_unet")
class UNetModel(TCNModel):
    """1D U-Net trained with the pipeline of ``dhruv_tcn``."""

    def _net_class(self) -> Callable[..., TCNNet]:
        """Network constructor with the configured number of levels.

        Returns:
            :class:`UNetNet` with ``levels`` set.
        """
        return functools.partial(UNetNet, levels=int(self.params.get("levels", DEFAULT_LEVELS)))
