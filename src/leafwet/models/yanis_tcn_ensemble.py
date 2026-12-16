"""Ensemble inside one network: several members sharing the weights of Dhruv's TCN.

Averaging networks trained with different seeds is the largest gain measured so far, but it
multiplies the size of the model. Here the members share every convolution and dense layer
(BatchEnsemble, Wen et al., 2020; TabM, Gorishniy et al., 2025). Each member only owns:

* a random sign per input, fixed at initialisation then trained, which makes members different;
* a scale per input and output channel of each shared layer, and a bias;
* its own output layers.

Members are trained separately (the loss is computed on each member's prediction, not on their
mean); the prediction is their average. The size is close to one TCN, but the computing time grows
with the number of members. Inputs, losses and training are those of
:mod:`leafwet.models.dhruv_tcn`.
"""

import functools
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from leafwet.models.dhruv_tcn import TCNModel, TCNNet
from leafwet.models.registry import register

DEFAULT_MEMBERS = 4
"""Default number of members."""

HEADS = ("hour_wet_head", "hour_dur_head")
"""Hourly output layers, replaced by one layer per member."""


def _per_row(values: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Expand one vector per member to the rows of a batch holding the members in sequence.

    Args:
        values: ``(members, channels)``.
        x: ``(members × batch, channels)`` or ``(members × batch, channels, hours)``.

    Returns:
        Tensor that broadcasts with ``x``.
    """
    rows = values.repeat_interleave(len(x) // len(values), dim=0)
    return rows.unsqueeze(-1) if x.dim() == 3 else rows


class MemberInput(nn.Module):
    """Random sign of each input for each member (the source of their diversity)."""

    def __init__(self, members: int, inputs: int) -> None:
        """Draw the signs.

        Args:
            members: Number of members.
            inputs: Number of inputs.
        """
        super().__init__()
        self.scale = nn.Parameter(torch.randint(0, 2, (members, inputs)).float() * 2 - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Copy the batch once per member and apply its signs.

        Args:
            x: ``(batch, inputs)`` or ``(batch, inputs, hours)``.

        Returns:
            The members' inputs in sequence, ``(members × batch, …)``.
        """
        copies = x.repeat(len(self.scale), *([1] * (x.dim() - 1)))
        return copies * _per_row(self.scale, copies)


class SharedLayer(nn.Module):
    """Convolution or dense layer shared by the members, with scales and a bias per member."""

    def __init__(self, layer: nn.Conv1d | nn.Linear, members: int) -> None:
        """Wrap a layer.

        Args:
            layer: Shared layer (its own bias is kept as the common part).
            members: Number of members.
        """
        super().__init__()
        self.layer = layer
        outputs, inputs = layer.weight.shape[:2]
        self.scale_in = nn.Parameter(torch.ones(members, inputs))
        self.scale_out = nn.Parameter(torch.ones(members, outputs))
        self.bias = nn.Parameter(torch.zeros(members, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the shared weights between the member's scales.

        Args:
            x: ``(members × batch, inputs[, hours])``.

        Returns:
            ``(members × batch, outputs[, hours])``.
        """
        y = self.layer(x * _per_row(self.scale_in, x))
        return y * _per_row(self.scale_out, y) + _per_row(self.bias, y)


class MemberHead(nn.Module):
    """Independent output layer for each member."""

    def __init__(self, layers: list[nn.Module]) -> None:
        """Store one layer per member.

        Args:
            layers: The layers.
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply each layer to the rows of its member.

        Args:
            x: ``(members × batch, …)``.

        Returns:
            Outputs in the same order.
        """
        parts = x.chunk(len(self.layers))
        return torch.cat([layer(part) for layer, part in zip(self.layers, parts, strict=True)])


def _share_layers(module: nn.Module, members: int) -> None:
    """Wrap every convolution and dense layer of a module, in place.

    Args:
        module: Module to convert.
        members: Number of members.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv1d | nn.Linear):
            setattr(module, name, SharedLayer(child, members))
        elif not isinstance(child, MemberHead):
            _share_layers(child, members)


class EnsembleTCNNet(TCNNet):
    """TCN holding several members."""

    def __init__(self, members: int, **kwargs: Any) -> None:
        """Build the reference network, then convert it.

        Args:
            members: Number of members.
            **kwargs: Arguments of :class:`~leafwet.models.dhruv_tcn.TCNNet`.

        Raises:
            ValueError: If ``members`` is not positive.
        """
        if members < 1:
            raise ValueError(f"members must be at least 1, got {members}")
        super().__init__(**kwargs)
        channels = kwargs["hidden_channels"]
        for name in HEADS:
            setattr(self, name, MemberHead([nn.Conv1d(channels, 1, 1) for _ in range(members)]))
        last = self.daily_head[-1]
        self.daily_head[-1] = MemberHead(
            [nn.Linear(last.in_features, last.out_features) for _ in range(members)]
        )
        _share_layers(self, members)
        self.members = members
        self.member_x = MemberInput(members, kwargs["seq_channels"])
        self.member_static = MemberInput(members, kwargs["static_size"])
        self.member_daily = MemberInput(members, kwargs["daily_size"])

    def forward(
        self,
        x: torch.Tensor,
        static: torch.Tensor | None = None,
        daily: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Predict with every member.

        Args:
            x: ``(batch, channels, hours)``.
            static: Site and season.
            daily: Daily context.

        Returns:
            The outputs of the reference network: the members in sequence
            (``members × batch`` rows) while training, their mean otherwise.
        """
        static = x.new_zeros((len(x), self.static_size)) if static is None else static
        daily = x.new_zeros((len(x), self.daily_size)) if daily is None else daily
        outputs = super().forward(
            self.member_x(x), self.member_static(static), self.member_daily(daily)
        )
        if self.training:
            return outputs
        return tuple(output.unflatten(0, (self.members, -1)).mean(dim=0) for output in outputs)


@register("yanis_tcn_ensemble")
class TCNEnsembleModel(TCNModel):
    """Several TCNs in one, trained with the pipeline of ``dhruv_tcn``."""

    def _net_class(self) -> Callable[..., TCNNet]:
        """Network constructor with the configured number of members.

        Returns:
            :class:`EnsembleTCNNet` with ``members`` set.
        """
        return functools.partial(
            EnsembleTCNNet, members=int(self.params.get("members", DEFAULT_MEMBERS))
        )
