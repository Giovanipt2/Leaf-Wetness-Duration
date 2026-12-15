"""Family E: bidirectional GRU over the hourly window of each day (Giovani's track, DEC-057).

Nowcasting, not forecasting: every input of the window is known at prediction time, so the
recurrence reads it in both directions. Parameters: those of
:data:`~leafwet.models.sequence_base.COMMON_DEFAULTS` (``hidden_size``, ``num_layers``,
``dropout``…). Training, loss and prediction: :mod:`leafwet.models.sequence_base`.
"""

import torch
from torch import nn

from leafwet.models.registry import register
from leafwet.models.sequence_base import SequenceModel


class _BidirectionalGRU(nn.Module):
    """GRU returning only its output sequence."""

    def __init__(self, hidden: int, layers: int, dropout: float) -> None:
        """Build the recurrence.

        Args:
            hidden: Input and hidden width.
            layers: Stacked layers.
            dropout: Dropout between layers (ignored with one layer).
        """
        super().__init__()
        self.gru = nn.GRU(
            hidden,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode a batch of sequences.

        Args:
            inputs: ``[B, L, hidden]``.

        Returns:
            ``[B, L, 2 × hidden]``.
        """
        output, _ = self.gru(inputs)
        return output


@register("giovani_seq_gru")
class SequenceGRU(SequenceModel):
    """Hourly bidirectional GRU summed to the daily wetness duration."""

    def build_encoder(self, hidden: int, length: int) -> tuple[nn.Module, int]:
        """Bidirectional GRU encoder.

        Args:
            hidden: Width of the projected inputs.
            length: Window length (unused by the recurrence).

        Returns:
            The encoder and its output width (2 × hidden).
        """
        layers, dropout = int(self._param("num_layers")), float(self._param("dropout"))
        return _BidirectionalGRU(hidden, layers, dropout), 2 * hidden
