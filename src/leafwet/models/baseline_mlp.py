"""Baseline E0: a small MLP on the daily features — template for PyTorch models.

Shows how a network uses the shared training tools:

* everything learned (median imputation, standardisation) is computed in ``fit`` from ``train``;
* :func:`~leafwet.training.loop.train_with_checkpoints` runs the epochs with
  :class:`~leafwet.training.early_stopping.EarlyStopping` on the validation fold (DEC-025),
  writes ``last.pt`` / ``best.pt`` in ``work_dir`` (exact resume after a crash) and leaves the
  **best epoch's weights** in the network;
* randomness only comes from the generators seeded by the runner (``torch.randperm``, dropout).

Without a validation bundle (final model) it trains ``max_epochs`` epochs and keeps the epoch
with the lowest training loss; set ``max_epochs`` to the CV ``median_best_epoch`` (DEC-025).
"""

import os
import tempfile
from typing import Any, Self

import numpy as np
import torch

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DAILY_TARGET
from leafwet.data.features import daily_features
from leafwet.models.base import BaseModel
from leafwet.models.registry import register
from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.training.torch_cost import count_parameters, flops_per_sample
from leafwet.utils.device import resolve_device
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

DEFAULTS: dict[str, Any] = {
    "hidden_sizes": [64, 32],
    "dropout": 0.1,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "batch_size": 1024,
    "max_epochs": 50,
    "patience": 5,
    "device": "cpu",
}
"""Default hyperparameters (overridden by ``configs/models/baseline_mlp.yaml``)."""

MIN_STD = 1e-6
"""Floor of the feature standard deviations (constant features)."""


def build_network(n_inputs: int, hidden_sizes: list[int], dropout: float) -> torch.nn.Module:
    """Fully connected network with ReLU and dropout, one output.

    Args:
        n_inputs: Number of input features.
        hidden_sizes: Width of each hidden layer.
        dropout: Dropout probability after each hidden layer.

    Returns:
        The network.
    """
    layers: list[torch.nn.Module] = []
    width = n_inputs
    for size in hidden_sizes:
        layers += [torch.nn.Linear(width, size), torch.nn.ReLU(), torch.nn.Dropout(dropout)]
        width = size
    layers.append(torch.nn.Linear(width, 1))
    return torch.nn.Sequential(*layers)


@register("baseline_mlp")
class MLPModel(BaseModel):
    """MLP regression of ``dh`` with L1 loss, early stopping and checkpoints."""

    def _param(self, key: str) -> Any:
        """Read a hyperparameter, falling back to :data:`DEFAULTS`.

        Args:
            key: Parameter name.

        Returns:
            Its value.
        """
        return self.params.get(key, DEFAULTS[key])

    def _to_tensor(self, bundle: DataBundle) -> torch.Tensor:
        """Impute and standardise the features with the statistics learned in ``fit``.

        Args:
            bundle: Data to encode.

        Returns:
            Float tensor on the model device, one row per row of ``bundle.daily``.
        """
        features = daily_features(bundle, self.feature_names_).fillna(self.medians_)
        values = ((features - self.means_) / self.stds_).to_numpy(dtype=np.float32)
        return torch.from_numpy(values).to(self.device_)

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
        features = daily_features(train)
        self.feature_names_ = list(features.columns)
        self.medians_ = features.median()
        filled = features.fillna(self.medians_)
        self.means_ = filled.mean()
        self.stds_ = filled.std().clip(lower=MIN_STD)
        known = train.daily[DAILY_TARGET].notna().to_numpy()
        x_train = self._to_tensor(train)[torch.tensor(known)]
        y_train = torch.tensor(
            train.daily[DAILY_TARGET].to_numpy(dtype=np.float32)[known], device=self.device_
        )
        if valid is not None:
            valid_known = torch.tensor(valid.daily[DAILY_TARGET].notna().to_numpy())
            x_valid = self._to_tensor(valid)[valid_known]
            y_valid = torch.tensor(
                valid.daily[DAILY_TARGET].to_numpy(dtype=np.float32), device=self.device_
            )[valid_known]

        self.net_ = build_network(
            len(self.feature_names_), list(self._param("hidden_sizes")), self._param("dropout")
        ).to(self.device_)
        optimizer = torch.optim.Adam(
            self.net_.parameters(),
            lr=self._param("learning_rate"),
            weight_decay=self._param("weight_decay"),
        )
        batch_size = int(self._param("batch_size"))
        last_loss = {"value": float("inf")}

        def train_one_epoch(epoch: int) -> float:
            """Shuffle and run one pass of mini-batches.

            Args:
                epoch: Epoch index (unused; the order comes from the seeded generator).

            Returns:
                Mean training L1 loss.
            """
            order = torch.randperm(len(x_train)).to(self.device_)
            losses = []
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                optimizer.zero_grad()
                prediction = self.net_(x_train[batch]).squeeze(1)
                loss = torch.nn.functional.l1_loss(prediction, y_train[batch])
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            last_loss["value"] = float(np.mean(losses))
            return last_loss["value"]

        def evaluate() -> float:
            """Validation MAE, or the epoch's training loss without validation.

            Returns:
                The metric used by early stopping.
            """
            if valid is None:
                return last_loss["value"]
            prediction = self.net_(x_valid).squeeze(1).clamp(0.0, 24.0)
            return torch.nn.functional.l1_loss(prediction, y_valid).item()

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
                on_epoch_end=lambda row, history: logger.debug("epoch %s", row),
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
            output = self.net_(self._to_tensor(bundle)).squeeze(1)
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
            ``n_parameters`` and ``flops_per_sample``.
        """
        example = torch.zeros(1, len(self.feature_names_), device=self.device_)
        return {
            "n_parameters": count_parameters(self.net_),
            "flops_per_sample": flops_per_sample(self.net_, example),
        }
