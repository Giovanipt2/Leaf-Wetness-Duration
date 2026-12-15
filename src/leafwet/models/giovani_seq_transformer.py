"""Family E: small Transformer encoder over the hourly window of each day (DEC-057).

Self-attention over the hours of the window (every input is known at prediction time:
nowcasting), with a learned position embedding per hour of the window. Extra parameters:
``num_heads`` (default 4) and ``feedforward_factor`` (default 4); ``hidden_size`` is the model
width and must be divisible by ``num_heads``. Training, loss and prediction:
:mod:`leafwet.models.sequence_base`.
"""

from typing import Any, ClassVar

import torch
from torch import nn

from leafwet.models.registry import register
from leafwet.models.sequence_base import COMMON_DEFAULTS, SequenceModel

TRANSFORMER_DEFAULTS: dict[str, Any] = {
    **COMMON_DEFAULTS,
    "hidden_size": 64,
    "num_heads": 4,
    "feedforward_factor": 4,
}
"""Defaults of the Transformer (narrower than the GRU)."""


class _Encoder(nn.Module):
    """Learned position embedding + pre-norm Transformer encoder."""

    def __init__(
        self, hidden: int, length: int, layers: int, heads: int, factor: int, dropout: float
    ) -> None:
        """Build the encoder.

        Args:
            hidden: Model width.
            length: Window length (number of positions).
            layers: Encoder layers.
            heads: Attention heads.
            factor: Feed-forward width / model width.
            dropout: Dropout rate.
        """
        super().__init__()
        self.position = nn.Parameter(torch.zeros(1, length, hidden))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            hidden,
            heads,
            dim_feedforward=factor * hidden,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode a batch of sequences.

        Args:
            inputs: ``[B, L, hidden]``.

        Returns:
            ``[B, L, hidden]``.
        """
        return self.encoder(inputs + self.position[:, : inputs.shape[1]])


@register("giovani_seq_transformer")
class SequenceTransformer(SequenceModel):
    """Hourly Transformer summed to the daily wetness duration."""

    DEFAULTS: ClassVar[dict[str, Any]] = TRANSFORMER_DEFAULTS

    def build_encoder(self, hidden: int, length: int) -> tuple[nn.Module, int]:
        """Transformer encoder.

        Args:
            hidden: Model width.
            length: Window length.

        Returns:
            The encoder and its output width (hidden).

        Raises:
            ValueError: If ``hidden_size`` is not divisible by ``num_heads``.
        """
        heads = int(self._param("num_heads"))
        if hidden % heads:
            raise ValueError(f"hidden_size {hidden} must be divisible by num_heads {heads}")
        encoder = _Encoder(
            hidden,
            length,
            int(self._param("num_layers")),
            heads,
            int(self._param("feedforward_factor")),
            float(self._param("dropout")),
        )
        return encoder, hidden
