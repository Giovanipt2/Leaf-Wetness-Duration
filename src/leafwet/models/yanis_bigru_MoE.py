"""Bidirectional GRU with a sparse mixture-of-experts hourly output head (family E).

The backbone and inputs are identical to :mod:`leafwet.models.yanis_bigru`: a bidirectional GRU
reads the ``context_days`` days before the predicted day plus the 24 hours of the day, with
optional simulator inputs (flag ``simulator``), hour-of-day encodings, missing-input share and,
with flag ``daily_context``, the encoded daily inputs, site and season projected to a static
vector concatenated to every horizon state.

Instead of one hourly output head, the model has ``num_experts`` identical expert heads (8 by
default). Each expert mirrors the original GRU output head and produces one wetness logit per
hour of the target day (24 outputs). Expert 0 is a shared expert that is **always activated**;
the router pools the 24 horizon states and selects the ``top_k`` best experts among the
remaining routed experts (1 by default). A softmax over the shared score and the selected routed
scores gives the mixture weights. A light load-balancing loss (``balance_weight``) discourages
collapse to a single routed expert.

The loss is unchanged: L1 error of the daily sum (``dh``) plus ``hourly_weight`` times the
hourly cross-entropy of ``h``, plus the router load-balancing term. Medians, means and standard
deviations are learned in ``fit`` from the training bundle only. Missing hours and days are
imputed and masked, so predictions are always finite.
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
from leafwet.models.base import BaseModel
from leafwet.models.registry import register
from leafwet.models.yanis_bigru import (
    DAILY_CONTEXT_FLAG,
    HOURS,
    KEYS,
    MIN_STD,
    PREDICT_BATCH,
    SIMULATOR_FLAG,
    hourly_inputs,
    static_inputs,
)
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.training.torch_cost import count_parameters, flops_per_sample
from leafwet.utils.device import as_float32_tensor, resolve_device
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "context_days": 2,
    "hidden_size": 96,
    "num_layers": 2,
    "static_size": 32,
    "head_size": 32,
    "dropout": 0.34881559796363243,
    "num_experts": 8,
    "top_k": 1,
    "balance_weight": 0.01,
    "hourly_weight": 1.0,
    "learning_rate": 0.00033965402163917304,
    "weight_decay": 5.59922365406335e-05,
    "clip_norm": 1.0,
    "batch_size": 512,
    "max_epochs": 60,
    "patience": 8,
    "device": "auto",
}
"""Default hyperparameters, starting from the best ``yanis_gru_tuning`` configuration."""


def _make_head(width: int, head_size: int, dropout: float) -> torch.nn.Sequential:
    """Build one expert head, identical to :class:`~leafwet.models.yanis_bigru.BiGRUNetwork`'s head.

    Args:
        width: Input width of each hourly state.
        head_size: Hidden width of the head.
        dropout: Dropout probability.

    Returns:
        The expert head, mapping ``(batch, hours, width)`` to ``(batch, hours, 1)``.
    """
    return torch.nn.Sequential(
        torch.nn.Dropout(dropout),
        torch.nn.Linear(width, head_size),
        torch.nn.ReLU(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(head_size, 1),
    )


class BiGRUMoENetwork(torch.nn.Module):
    """Bidirectional GRU with one shared and ``num_experts - 1`` routed expert heads."""

    def __init__(
        self,
        n_hourly: int,
        n_static: int,
        hidden_size: int,
        num_layers: int,
        static_size: int,
        head_size: int,
        dropout: float,
        num_experts: int = 8,
        top_k: int = 1,
    ) -> None:
        """Build the backbone, the router and the expert heads.

        Args:
            n_hourly: Hourly input channels.
            n_static: Daily inputs (0: no daily branch).
            hidden_size: GRU units per direction.
            num_layers: GRU layers.
            static_size: Width of the daily branch.
            head_size: Hidden width of every expert head (same size as the base GRU head).
            dropout: Dropout probability (between GRU layers, daily branch and heads).
            num_experts: Total number of experts, including the always-active shared expert.
            top_k: Number of routed experts selected per station-day.

        Raises:
            ValueError: If ``num_experts`` < 2 or ``top_k`` is not in ``1..num_experts - 1``.
        """
        super().__init__()
        if num_experts < 2:
            raise ValueError(f"num_experts must be >= 2, got {num_experts}")
        if not 1 <= top_k <= num_experts - 1:
            raise ValueError(f"top_k must be between 1 and {num_experts - 1}, got {top_k}")
        self.num_experts = num_experts
        self.top_k = top_k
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
        self.router = torch.nn.Linear(width, num_experts)
        self.experts = torch.nn.ModuleList(
            [_make_head(width, head_size, dropout) for _ in range(num_experts)]
        )

    def _states(self, hourly: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """Encode the hourly states of the target day, with optional static context.

        Args:
            hourly: ``(batch, hours, channels)``.
            static: ``(batch, daily inputs)``.

        Returns:
            ``(batch, 24, width)`` states before the output heads.
        """
        states = self.gru(hourly)[0][:, -HOURS:]
        if self.static is not None:
            context = self.static(static).unsqueeze(1).expand(-1, HOURS, -1)
            states = torch.cat([states, context], dim=2)
        return states

    def forward_with_aux(
        self, hourly: torch.Tensor, static: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wetness logits of the target day and the router load-balancing loss.

        Expert 0 (shared) is always in the active set; the router selects ``top_k`` of the
        remaining ``num_experts - 1`` routed experts. Their scores are normalized with a softmax
        over the shared expert plus the selected routed experts, and the resulting mixture
        combines the expert logits.

        Args:
            hourly: ``(batch, hours, channels)``.
            static: ``(batch, daily inputs)``.

        Returns:
            ``(logits, aux_loss)`` with ``logits`` of shape ``(batch, 24)`` and a scalar
            load-balancing loss.
        """
        states = self._states(hourly, static)
        pooled = states.mean(dim=1)
        router_logits = self.router(pooled)
        shared_score = router_logits[:, :1]
        routed_scores = router_logits[:, 1:]
        top_scores, top_index = torch.topk(
            routed_scores, k=self.top_k, dim=1, largest=True, sorted=True
        )
        active_scores = torch.cat([shared_score, top_scores], dim=1)
        active_weights = torch.softmax(active_scores, dim=1)

        # Every expert has the same architecture/output size as the original GRU head (24 logits).
        expert_outputs = torch.stack([expert(states) for expert in self.experts], dim=1).squeeze(
            -1
        )  # (batch, num_experts, 24)
        shared_logits = expert_outputs[:, 0]
        routed_logits = expert_outputs[:, 1:]
        selected = torch.gather(
            routed_logits,
            1,
            top_index.unsqueeze(-1).expand(-1, -1, HOURS),
        )  # (batch, top_k, 24)
        logits = active_weights[:, :1] * shared_logits + (
            active_weights[:, 1:].unsqueeze(-1) * selected
        ).sum(dim=1)

        # Switch-style load-balancing loss on the routed experts only.
        routed_probs = torch.softmax(routed_scores, dim=1)
        load_mask = torch.zeros_like(routed_probs)
        load_mask.scatter_(1, top_index, 1.0)
        load = load_mask.mean(dim=0) / self.top_k
        importance = routed_probs.mean(dim=0)
        aux_loss = (self.num_experts - 1) * (load * importance).sum()
        return logits, aux_loss

    def forward(self, hourly: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """Wetness logits of the 24 target-day hours (used for prediction and FLOP counting).

        Args:
            hourly: ``(batch, hours, channels)``.
            static: ``(batch, daily inputs)``.

        Returns:
            ``(batch, 24)`` logits.
        """
        logits, _ = self.forward_with_aux(hourly, static)
        return logits


class _CostProbe(torch.nn.Module):
    """Network seen as a function of its hourly input only, for the FLOP counter."""

    def __init__(self, network: BiGRUMoENetwork, n_static: int) -> None:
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


@register("yanis_bigru_MoE")
class BiGRUMoEModel(BaseModel):
    """Bidirectional GRU with 8 mixed expert output heads (1 shared + routed)."""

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
        hourly = hourly_inputs(bundle, self.flags.get(SIMULATOR_FLAG, False))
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

    def _logits_with_aux(
        self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the network on some daily rows.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            ``(logits, aux_loss)`` with logits ``(rows, 24)``.
        """
        days, windows, static = inputs
        return self.net_.forward_with_aux(days[windows[rows]].flatten(1, 2), static[rows])

    def _logits(self, inputs: tuple[torch.Tensor, ...], rows: torch.Tensor) -> torch.Tensor:
        """Logits of some daily rows, without the auxiliary routing loss.

        Args:
            inputs: Tensors of :meth:`_encode`.
            rows: Positions of the daily rows.

        Returns:
            ``(rows, 24)`` logits.
        """
        return self._logits_with_aux(inputs, rows)[0]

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
        self.net_ = BiGRUMoENetwork(
            self.n_channels_,
            self.n_static_,
            hidden_size=int(self._param("hidden_size")),
            num_layers=int(self._param("num_layers")),
            static_size=int(self._param("static_size")),
            head_size=int(self._param("head_size")),
            dropout=float(self._param("dropout")),
            num_experts=int(self._param("num_experts")),
            top_k=int(self._param("top_k")),
        ).to(self.device_)
        optimizer = torch.optim.AdamW(
            self.net_.parameters(),
            lr=self._param("learning_rate"),
            weight_decay=self._param("weight_decay"),
        )
        batch_size = int(self._param("batch_size"))
        hourly_weight = float(self._param("hourly_weight"))
        balance_weight = float(self._param("balance_weight"))
        last_loss = {"value": float("inf")}

        def batch_loss(batch: torch.Tensor) -> torch.Tensor:
            """L1 loss of the daily sum plus weighted hourly BCE and load balancing.

            Args:
                batch: Positions of the daily rows.

            Returns:
                Scalar loss.
            """
            logits, aux_loss = self._logits_with_aux(inputs, batch)
            loss = functional.l1_loss(logits.sigmoid().sum(dim=1), daily_target[batch])
            if hourly_weight > 0:
                target = hourly_target[batch]
                known = ~torch.isnan(target)
                entropy = functional.binary_cross_entropy_with_logits(
                    logits, torch.nan_to_num(target), reduction="none"
                )
                loss = loss + hourly_weight * (entropy * known).sum() / known.sum().clamp(min=1)
            if balance_weight > 0:
                loss = loss + balance_weight * aux_loss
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
