# ruff: noqa: N999 -- the module, model registry name and config file match yanis_timeFilter.
"""Family E: TimeFilter patch-specific spatio-temporal graph over the hourly window (DEC-057).

Adaptation of TimeFilter (Hu et al., ICML 2025) to the station-day nowcasting task. One sample
is the hourly window of ``window_hours`` before day D plus the 24 hours of D, kept as the raw
channels of :mod:`leafwet.data.sequences` (10 hourly values, their 10 missing masks and the 3
time channels):

1. every channel's window is split into non-overlapping patches of ``patch_len`` hours
   (left-padded when the window is not a multiple of ``patch_len``); each patch is linearly
   embedded to ``hidden_size`` and gets a positional encoding and the daily context vector;
2. the nodes are the ``n_channels × n_patches`` patches. A multi-head dot-product similarity
   keeps the ``alpha`` fraction of nearest neighbours per node; the three edge regions are
   temporal (same channel), spatial (same patch across channels) and spatial-temporal (neither);
3. a noisy three-expert router with dynamic top-p allocation filters every ego graph, with a
   load-balancing + routing-entropy auxiliary loss (``moe_loss_weight`` in the D-loss);
4. residual graph-convolution + feed-forward blocks refine the patch tokens; channels are
   mean-pooled per patch and a linear head emits the 24 hourly wetness logits of day D.

``dh`` is the sum of the 24 sigmoid fractions. Training, D-loss, early stopping, checkpoints
and prediction are shared by :mod:`leafwet.models.sequence_base`.
"""

import math
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from leafwet.data.sequences import HOURS_PER_DAY
from leafwet.models.registry import register
from leafwet.models.sequence_base import COMMON_DEFAULTS, SequenceModel

TIMEFILTER_DEFAULTS: dict[str, Any] = {
    **COMMON_DEFAULTS,
    "hidden_size": 64,
    "patch_len": 16,
    "num_heads": 4,
    "num_layers": 2,
    "feedforward_factor": 2,
    "alpha": 0.1,
    "top_p": 0.5,
    "batch_size": 64,
    "moe_loss_weight": 0.05,
}
"""Defaults of the TimeFilter adaptation (graph nodes are hourly channels × time patches)."""

EXPERT_COUNT = 3
"""Temporal, spatial and spatial-temporal routing experts."""

ROUTING_ENTROPY_WEIGHT = 0.1
"""Relative weight of the routing entropy inside the auxiliary routing loss."""


def region_masks(n_channels: int, n_patches: int) -> torch.Tensor:
    """Masks of the three dependency regions of every node's ego graph.

    Nodes are ordered channel-major: node ``k = channel * n_patches + patch``. Two distinct
    nodes are temporal when they share the channel, spatial when they share the patch and
    spatial-temporal otherwise; the diagonal belongs to no region.

    Args:
        n_channels: Number of hourly channels.
        n_patches: Number of time patches per channel.

    Returns:
        ``[n_nodes, 3, n_nodes]`` float32 masks in the order temporal, spatial,
        spatial-temporal.

    Raises:
        ValueError: If ``n_channels`` or ``n_patches`` is not positive.
    """
    if n_channels < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")
    if n_patches < 1:
        raise ValueError(f"n_patches must be >= 1, got {n_patches}")
    node = torch.arange(n_channels * n_patches)
    channel = node // n_patches
    patch = node % n_patches
    same_channel = channel[:, None] == channel[None, :]
    same_patch = patch[:, None] == patch[None, :]
    self_edge = node[:, None] == node[None, :]
    temporal = same_channel & ~self_edge
    spatial = same_patch & ~self_edge
    spatial_temporal = ~(same_channel | same_patch)
    return torch.stack([temporal, spatial, spatial_temporal], dim=1).to(torch.float32)


def sinusoidal_positions(n_nodes: int, dim: int) -> torch.Tensor:
    """Fixed transformer sinusoidal encoding of the flattened patch-node positions.

    Args:
        n_nodes: Number of graph nodes.
        dim: Embedding width (odd widths are supported).

    Returns:
        ``[1, n_nodes, dim]`` float32 positional encoding.
    """
    position = torch.arange(n_nodes, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    encoding = torch.zeros(n_nodes, dim, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * frequencies[: encoding[:, 0::2].shape[1]])
    encoding[:, 1::2] = torch.cos(position * frequencies[: encoding[:, 1::2].shape[1]])
    return encoding.unsqueeze(0)


class PatchRouter(nn.Module):
    """Patch-specific three-expert router with noisy top-p dynamic expert allocation."""

    def __init__(self, n_nodes: int, top_p: float, noise_epsilon: float = 1e-2) -> None:
        """Build the router.

        Args:
            n_nodes: Number of graph nodes (also the input width of the gate).
            top_p: Nucleus threshold; the smallest sorted prefix of expert probabilities whose
                cumulative probability reaches ``top_p`` is selected for each patch.
            noise_epsilon: Added to the softplus noise standard deviation during training.

        Raises:
            ValueError: If ``n_nodes`` < 1 or ``top_p`` is outside (0, 1].
        """
        super().__init__()
        if n_nodes < 1:
            raise ValueError(f"n_nodes must be >= 1, got {n_nodes}")
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        self.top_p = top_p
        self.noise_epsilon = noise_epsilon
        self.gate = nn.Linear(n_nodes, EXPERT_COUNT, bias=False)
        self.noise = nn.Linear(n_nodes, EXPERT_COUNT, bias=False)

    def forward(self, adjacency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route every patch to one or more dependency filters.

        Args:
            adjacency: ``[B, H, n, n]`` kNN-sparsified adjacency rows per patch.

        Returns:
            ``[B, H, n, 3]`` normalised routing weights of the selected experts and the scalar
            auxiliary loss (load-balancing coefficient of variation + entropy term).
        """
        batch, heads, n_nodes, _ = adjacency.shape
        rows = adjacency.reshape(batch * heads, n_nodes, n_nodes)
        clean_logits = self.gate(rows)
        if self.training:
            noise_std = functional.softplus(self.noise(rows)) + self.noise_epsilon
            logits = clean_logits + torch.randn_like(clean_logits) * noise_std
        else:
            logits = clean_logits
        probabilities = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_index = torch.sort(probabilities, dim=-1, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        kept_sorted = torch.cat(
            [
                torch.ones_like(cumulative[..., :1], dtype=torch.bool),
                cumulative[..., :-1] < self.top_p,
            ],
            dim=-1,
        )
        selected = torch.zeros_like(sorted_probs).scatter(
            -1, sorted_index, kept_sorted.to(sorted_probs.dtype)
        )
        gates = probabilities * selected
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        gates = gates.reshape(batch, heads, n_nodes, EXPERT_COUNT)
        entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=-1).mean()
        mass = gates.mean(dim=(0, 1, 2))
        load = mass.var(unbiased=False) / (mass.mean().pow(2) + 1e-10)
        return gates, load + ROUTING_ENTROPY_WEIGHT * entropy


class GraphFilter(nn.Module):
    """TimeFilter adaptive graph learning: kNN graph, MoE filtration and graph convolution."""

    def __init__(
        self,
        dim: int,
        n_nodes: int,
        n_heads: int,
        alpha: float,
        top_p: float,
        dropout: float,
    ) -> None:
        """Build the graph filter.

        Args:
            dim: Model width.
            n_nodes: Number of graph nodes.
            n_heads: Number of similarity heads; must divide ``dim``.
            alpha: Fraction of nearest neighbours kept per node (in (0, 1]).
            top_p: Nucleus threshold of the patch-specific router.
            dropout: Dropout rate on the adjacency matrix.

        Raises:
            ValueError: If ``dim`` is not divisible by ``n_heads`` or ``alpha`` is invalid.
        """
        super().__init__()
        if n_heads < 1 or dim % n_heads:
            raise ValueError(f"hidden_size {dim} must be divisible by num_heads {n_heads}")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_nodes = n_nodes
        self.alpha = alpha
        self.query = nn.Linear(self.head_dim, self.head_dim)
        self.key = nn.Linear(self.head_dim, self.head_dim)
        self.value = nn.Linear(dim, dim)
        self.router = PatchRouter(n_nodes, top_p)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, values: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Filter the spatial-temporal graph and aggregate neighbour messages.

        Args:
            values: ``[B, n, D]`` node tokens.
            masks: ``[n, 3, n]`` region masks.

        Returns:
            ``[B, n, D]`` updated tokens and the routing auxiliary loss.

        Raises:
            ValueError: If the node count differs from the configured one.
        """
        batch, n_nodes, dim = values.shape
        if n_nodes != self.n_nodes:
            raise ValueError(f"expected {self.n_nodes} graph nodes, got {n_nodes}")
        heads, head_dim = self.n_heads, self.head_dim
        tokens = values.reshape(batch, n_nodes, heads, head_dim)
        query = self.query(tokens).permute(0, 2, 1, 3)
        key = self.key(tokens).permute(0, 2, 1, 3)
        scores = torch.einsum("bhid,bhjd->bhij", query, key) * head_dim**-0.5
        adjacency = functional.gelu(scores)
        k = max(1, min(n_nodes, int(self.alpha * n_nodes)))
        neighbours = torch.topk(adjacency, k, dim=-1).indices
        knn_mask = torch.zeros_like(adjacency).scatter(-1, neighbours, 1.0)
        adjacency = adjacency * knn_mask
        gates, aux_loss = self.router(adjacency)
        edge_mask = torch.einsum("bhli,lid->bhld", gates, masks)
        self_edge = torch.eye(n_nodes, device=values.device, dtype=values.dtype).view(
            1, 1, n_nodes, n_nodes
        )
        adjacency = torch.softmax(adjacency * edge_mask + self_edge, dim=-1)
        adjacency = functional.normalize(self.dropout(adjacency), p=1, dim=-1)
        projected = self.value(values).reshape(batch, n_nodes, heads, head_dim)
        output = torch.einsum("bhij,bjhd->bihd", adjacency, projected)
        return output.reshape(batch, n_nodes, dim), aux_loss


class GraphBlock(nn.Module):
    """Pre-norm graph-filter block with a feed-forward residual branch."""

    def __init__(
        self,
        dim: int,
        n_nodes: int,
        n_heads: int,
        feedforward_factor: int,
        alpha: float,
        top_p: float,
        dropout: float,
    ) -> None:
        """Build the block.

        Args:
            dim: Model width.
            n_nodes: Number of graph nodes.
            n_heads: Number of similarity heads.
            feedforward_factor: Feed-forward width multiplier.
            alpha: Fraction of nearest neighbours kept per node.
            top_p: Nucleus threshold of the router.
            dropout: Dropout rate.
        """
        super().__init__()
        self.norm_graph = nn.LayerNorm(dim)
        self.graph = GraphFilter(dim, n_nodes, n_heads, alpha, top_p, dropout)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, feedforward_factor * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_factor * dim, dim),
        )

    def forward(
        self, values: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply graph filtration and the feed-forward residual.

        Args:
            values: ``[B, n, D]`` node tokens.
            masks: ``[n, 3, n]`` region masks.

        Returns:
            ``[B, n, D]`` updated tokens and the routing auxiliary loss.
        """
        graph_output, aux_loss = self.graph(self.norm_graph(values), masks)
        values = values + graph_output
        values = values + self.ffn(self.norm_ffn(values))
        return values, aux_loss


class TimeFilterBackbone(nn.Module):
    """Stack of TimeFilter graph blocks."""

    def __init__(
        self,
        dim: int,
        n_nodes: int,
        num_layers: int,
        n_heads: int,
        feedforward_factor: int,
        alpha: float,
        top_p: float,
        dropout: float,
    ) -> None:
        """Build the backbone.

        Args:
            dim: Model width.
            n_nodes: Number of graph nodes.
            num_layers: Number of graph blocks (>= 1).
            n_heads: Number of similarity heads.
            feedforward_factor: Feed-forward width multiplier.
            alpha: Fraction of nearest neighbours kept per node.
            top_p: Nucleus threshold of the router.
            dropout: Dropout rate.

        Raises:
            ValueError: If ``num_layers`` < 1.
        """
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        self.blocks = nn.ModuleList(
            [
                GraphBlock(dim, n_nodes, n_heads, feedforward_factor, alpha, top_p, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, values: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run every graph block.

        Args:
            values: ``[B, n, D]`` node tokens.
            masks: ``[n, 3, n]`` region masks.

        Returns:
            ``[B, n, D]`` encoded tokens and the mean routing auxiliary loss over blocks.
        """
        total = values.new_zeros(())
        for block in self.blocks:
            values, aux_loss = block(values, masks)
            total = total + aux_loss
        return values, total / len(self.blocks)


class TimeFilterNet(nn.Module):
    """Patch embedding → TimeFilter graph backbone → 24 hourly wetness fractions."""

    def __init__(
        self,
        n_channels: int,
        n_context: int,
        hidden: int,
        length: int,
        patch_len: int,
        num_layers: int,
        num_heads: int,
        feedforward_factor: int,
        alpha: float,
        top_p: float,
        dropout: float,
    ) -> None:
        """Build the network.

        Args:
            n_channels: Hourly input channels (values, missing masks and time channels).
            n_context: Daily context features.
            hidden: Model width.
            length: Hourly window length (look-back + 24 hours of day D).
            patch_len: Patch length in hours.
            num_layers: Number of graph blocks.
            num_heads: Number of graph similarity heads.
            feedforward_factor: Feed-forward width multiplier.
            alpha: Fraction of nearest neighbours kept per node.
            top_p: Nucleus threshold of the router.
            dropout: Dropout rate.

        Raises:
            ValueError: If any hyperparameter is out of range.
        """
        super().__init__()
        if n_channels < 1:
            raise ValueError(f"n_channels must be >= 1, got {n_channels}")
        if n_context < 0:
            raise ValueError(f"n_context must be >= 0, got {n_context}")
        if hidden < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden}")
        if length < HOURS_PER_DAY:
            raise ValueError(f"length must be >= {HOURS_PER_DAY}, got {length}")
        if patch_len < 1:
            raise ValueError(f"patch_len must be >= 1, got {patch_len}")
        if num_heads < 1 or hidden % num_heads:
            raise ValueError(f"hidden_size {hidden} must be divisible by num_heads {num_heads}")
        if feedforward_factor < 1:
            raise ValueError(f"feedforward_factor must be >= 1, got {feedforward_factor}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        self.n_channels = n_channels
        self.n_context = n_context
        self.hidden = hidden
        self.length = length
        self.patch_len = patch_len
        self.n_patches = math.ceil(length / patch_len)
        self.pad_hours = self.n_patches * patch_len - length
        self.n_nodes = n_channels * self.n_patches
        self.patch_projection = nn.Linear(patch_len, hidden)
        self.register_buffer(
            "position", sinusoidal_positions(self.n_nodes, hidden), persistent=False
        )
        self.register_buffer(
            "region_masks", region_masks(n_channels, self.n_patches), persistent=False
        )
        self.context_projection = nn.Linear(n_context, hidden) if n_context > 0 else None
        self.input_dropout = nn.Dropout(dropout)
        self.backbone = TimeFilterBackbone(
            hidden,
            self.n_nodes,
            num_layers,
            num_heads,
            feedforward_factor,
            alpha,
            top_p,
            dropout,
        )
        self.head = nn.Linear((self.n_patches + 1) * hidden, HOURS_PER_DAY)
        self.aux_loss: torch.Tensor | None = None

    def forward(self, steps: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Predict the hourly wetness fractions of the 24 hours of day D.

        Args:
            steps: ``[B, L, C]`` hourly input window (the last 24 steps are day D).
            context: ``[B, n_context]`` daily context features.

        Returns:
            ``[B, 24]`` wetness fractions in (0, 1).

        Raises:
            ValueError: If the input shapes do not match the network.
        """
        batch, length, channels = steps.shape
        if channels != self.n_channels:
            raise ValueError(f"expected {self.n_channels} hourly channels, got {channels}")
        if length != self.length:
            raise ValueError(f"expected a window of {self.length} hours, got {length}")
        if context.shape != (batch, self.n_context):
            raise ValueError(
                f"expected context of shape ({batch}, {self.n_context}), got {tuple(context.shape)}"
            )
        values = steps.transpose(1, 2)
        if self.pad_hours:
            values = functional.pad(values, (self.pad_hours, 0))
        patches = values.reshape(batch, self.n_channels, self.n_patches, self.patch_len)
        tokens = self.patch_projection(patches).reshape(batch, self.n_nodes, self.hidden)
        if self.context_projection is not None:
            context_embedding = self.context_projection(context)
        else:
            context_embedding = tokens.new_zeros(batch, self.hidden)
        hidden = tokens + self.position + context_embedding.unsqueeze(1)
        hidden = self.input_dropout(hidden)
        hidden, aux_loss = self.backbone(hidden, self.region_masks)
        pooled = hidden.reshape(batch, self.n_channels, self.n_patches, self.hidden).mean(dim=1)
        pooled = pooled.reshape(batch, self.n_patches * self.hidden)
        logits = self.head(torch.cat([pooled, context_embedding], dim=-1))
        self.aux_loss = aux_loss if self.training else aux_loss.detach()
        return torch.sigmoid(logits)


@register("yanis_timeFilter")
class TimeFilterModel(SequenceModel):
    """TimeFilter patch-specific spatio-temporal graph summed to the daily wetness duration."""

    DEFAULTS: ClassVar[dict[str, Any]] = TIMEFILTER_DEFAULTS

    def build_network(self, n_channels: int, n_context: int, hidden: int, length: int) -> nn.Module:
        """Build the TimeFilter network.

        Args:
            n_channels: Hourly input channels of the window.
            n_context: Daily context features.
            hidden: Hidden width.
            length: Window length in hours.

        Returns:
            The network mapping hourly steps and daily context to 24 fractions.
        """
        return TimeFilterNet(
            n_channels=n_channels,
            n_context=n_context,
            hidden=hidden,
            length=length,
            patch_len=int(self._param("patch_len")),
            num_layers=int(self._param("num_layers")),
            num_heads=int(self._param("num_heads")),
            feedforward_factor=int(self._param("feedforward_factor")),
            alpha=float(self._param("alpha")),
            top_p=float(self._param("top_p")),
            dropout=float(self._param("dropout")),
        )

    def _loss(self, hours: torch.Tensor, daily: torch.Tensor, hourly: torch.Tensor) -> torch.Tensor:
        """D-loss plus the routing auxiliary loss of the last forward pass.

        Args:
            hours: Predicted fractions ``[B, 24]``.
            daily: Target ``dh`` ``[B]``.
            hourly: Target ``h`` ``[B, 24]`` (NaN = masked).

        Returns:
            The scalar loss.
        """
        loss = super()._loss(hours, daily, hourly)
        aux_loss = self.net_.aux_loss
        self.net_.aux_loss = None
        weight = float(self._param("moe_loss_weight"))
        if aux_loss is not None and weight > 0:
            loss = loss + weight * aux_loss
        return loss
