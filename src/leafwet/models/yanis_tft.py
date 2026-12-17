"""Temporal Fusion Transformer (Lim et al., 2021, doi:10.1016/j.ijforecast.2021.03.012).

The model reads the hours of the window and predicts the wetness of each hour of the day:

1. **variable selection**: each hourly input gets its own embedding, mixed with weights learned
   for each hour;
2. **bidirectional LSTM** over the hours;
3. **static enrichment**: the site and the season are added to every hour;
4. **self-attention**: every hour is compared with all the others;
5. **feed-forward** layer. A gate after each of the steps 2–5 lets the network skip it.

Adapted to this task: the weather of the whole day is known, so nothing is masked and the LSTM
reads both ways; the loss is L1 instead of quantiles; the variable selection does not read the
site. Inputs, scaling, output heads, losses and training are those of
:mod:`leafwet.models.dhruv_tcn`, so a comparison with it only measures the network.
"""

import functools
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional

from leafwet.models.dhruv_tcn import TCNModel, TCNNet, _group_norm
from leafwet.models.registry import register

DEFAULT_HEADS = 4
"""Default number of attention heads."""


class VariableSelection(nn.Module):
    """TFT variable selection: one embedding per input, mixed with weights learned per hour."""

    def __init__(self, inputs: int, channels: int, dropout: float) -> None:
        """Create the layer.

        Args:
            inputs: Hourly inputs.
            channels: Output channels.
            dropout: Dropout probability of the weighting network.
        """
        super().__init__()
        self.inputs = inputs
        self.embed = nn.Conv1d(inputs, inputs * channels, 1, groups=inputs)
        self.weigh = nn.Sequential(
            nn.Conv1d(inputs, channels, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, inputs, 1),
        )
        self.norm = _group_norm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Select and embed the inputs.

        Args:
            x: ``(batch, inputs, hours)``.

        Returns:
            ``(batch, channels, hours)``.
        """
        embedded = functional.gelu(self.embed(x)).unflatten(1, (self.inputs, -1))
        weights = self.weigh(x).softmax(dim=1).unsqueeze(2)
        return self.norm((weights * embedded).sum(dim=1))


class GatedResidual(nn.Module):
    """TFT gate: the network can skip a component it does not need."""

    def __init__(self, channels: int, dropout: float) -> None:
        """Create the gate.

        Args:
            channels: Channels.
            dropout: Dropout probability.
        """
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(channels, 2 * channels)
        self.norm = nn.LayerNorm(channels)

    def forward(self, update: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Add the gated update to the skip connection.

        Args:
            update: ``(batch, hours, channels)``.
            skip: Same shape.

        Returns:
            Same shape.
        """
        return self.norm(skip + functional.glu(self.gate(self.drop(update)), dim=-1))


class TFTBlock(nn.Module):
    """Core of the TFT: bidirectional LSTM, static enrichment, self-attention, feed-forward."""

    def __init__(self, channels: int, cond_dim: int, heads: int, dropout: float) -> None:
        """Create the block.

        Args:
            channels: Input and output channels (even, divisible by ``heads``).
            cond_dim: Size of the site and season condition.
            heads: Attention heads.
            dropout: Dropout probability.
        """
        super().__init__()
        self.lstm = nn.LSTM(channels, channels // 2, batch_first=True, bidirectional=True)
        self.enrich = nn.Sequential(
            nn.Linear(channels + cond_dim, channels), nn.ELU(), nn.Linear(channels, channels)
        )
        self.attention = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.feed = nn.Sequential(
            nn.Linear(channels, channels), nn.ELU(), nn.Linear(channels, channels)
        )
        self.gates = nn.ModuleList(GatedResidual(channels, dropout) for _ in range(4))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: ``(batch, channels, hours)``.
            cond: ``(batch, cond_dim)``.

        Returns:
            Tensor of the shape of ``x``.
        """
        h = x.transpose(1, 2)
        h = self.gates[0](self.lstm(h)[0], h)
        site = cond.unsqueeze(1).expand(-1, h.shape[1], -1)
        h = self.gates[1](self.enrich(torch.cat([h, site], dim=2)), h)
        h = self.gates[2](self.attention(h, h, h, need_weights=False)[0], h)
        return self.gates[3](self.feed(h), h).transpose(1, 2)


class TFTNet(TCNNet):
    """Output heads of the reference network on top of the TFT instead of the convolutions."""

    def __init__(self, attention_heads: int, **kwargs: Any) -> None:
        """Build the reference network, then replace its convolutions.

        Args:
            attention_heads: Attention heads.
            **kwargs: Arguments of :class:`~leafwet.models.dhruv_tcn.TCNNet`.
        """
        super().__init__(**kwargs)
        channels, dropout = kwargs["hidden_channels"], kwargs["dropout"]
        self.stem = VariableSelection(kwargs["seq_channels"], channels, dropout)
        self.blocks = nn.ModuleList(
            [TFTBlock(channels, kwargs["cond_dim"], attention_heads, dropout)]
        )


@register("yanis_tft")
class TFTModel(TCNModel):
    """Temporal Fusion Transformer trained with the pipeline of ``dhruv_tcn``."""

    def _net_class(self) -> Callable[..., TCNNet]:
        """Network constructor with the configured number of heads.

        Returns:
            :class:`TFTNet` with ``attention_heads`` set.
        """
        heads = int(self.params.get("attention_heads", DEFAULT_HEADS))
        return functools.partial(TFTNet, attention_heads=heads)
