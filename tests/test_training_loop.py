"""Tests of the epoch loop: exact resume after a crash and best weights restored."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.training.loop import train_with_checkpoints
from leafwet.utils.seeding import seed_everything

N_SAMPLES = 64
"""Number of synthetic training samples."""

N_FEATURES = 4
"""Number of input features."""

BATCH_SIZE = 16
"""Mini-batch size."""

MAX_EPOCHS = 6
"""Epochs of the reference training."""

CRASH_EPOCH = 4
"""Epoch during which the interrupted training crashes."""


class SimulatedCrashError(RuntimeError):
    """Simulated interruption."""


def make_problem() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed regression data (independent of the training seed).

    Returns:
        Training inputs and targets, validation inputs and targets.
    """
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(N_SAMPLES, N_FEATURES, generator=generator)
    y = x @ torch.tensor([1.0, -2.0, 0.5, 3.0]) + 0.1 * torch.randn(N_SAMPLES, generator=generator)
    return x[:48], y[:48], x[48:], y[48:]


def run_training(
    checkpoint_dir: Path, crash_at: int | None = None, patience: int = 100
) -> tuple[torch.nn.Module, Any]:
    """Train a small network whose epochs use Python, NumPy and PyTorch randomness.

    Args:
        checkpoint_dir: Folder of the checkpoints.
        crash_at: Epoch at which to raise :class:`SimulatedCrashError` midway (None: no crash).
        patience: Early-stopping patience.

    Returns:
        The model (holding the best weights) and the loop result.
    """
    seed_everything(0)
    x_train, y_train, x_valid, y_valid = make_problem()
    model = torch.nn.Sequential(
        torch.nn.Linear(N_FEATURES, 8),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(8, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    def train_one_epoch(epoch: int) -> float:
        """One epoch with shuffling (torch), target noise (NumPy) and batch skipping (Python).

        Args:
            epoch: Epoch index.

        Returns:
            Mean training loss.

        Raises:
            SimulatedCrashError: Midway through ``crash_at``.
        """
        order = torch.randperm(len(x_train))
        losses = []
        for start in range(0, len(order), BATCH_SIZE):
            if crash_at == epoch and start > 0:
                raise SimulatedCrashError(f"crash during epoch {epoch}")
            if random.random() < 0.1:
                continue
            batch = order[start : start + BATCH_SIZE]
            noise = torch.as_tensor(np.random.normal(0, 0.01, len(batch)), dtype=torch.float32)
            optimizer.zero_grad()
            loss = torch.nn.functional.l1_loss(
                model(x_train[batch]).squeeze(1), y_train[batch] + noise
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return float(np.mean(losses)) if losses else 0.0

    def evaluate() -> float:
        """Validation MAE (deterministic).

        Returns:
            The MAE.
        """
        return torch.nn.functional.l1_loss(model(x_valid).squeeze(1), y_valid).item()

    result = train_with_checkpoints(
        model,
        optimizer,
        train_one_epoch,
        evaluate,
        max_epochs=MAX_EPOCHS,
        early_stopping=EarlyStopping(patience=patience),
        checkpointer=Checkpointer(checkpoint_dir),
    )
    return model, result


def test_resume_after_crash_is_identical_to_uninterrupted_training(tmp_path: Path) -> None:
    """Crash midway through epoch 4, resume in a fresh model: same weights and history."""
    reference_model, reference = run_training(tmp_path / "reference")
    with pytest.raises(SimulatedCrashError):
        run_training(tmp_path / "resumed", crash_at=CRASH_EPOCH)
    resumed_model, resumed = run_training(tmp_path / "resumed")
    assert resumed.resumed_from == CRASH_EPOCH - 1
    assert resumed.history == reference.history
    assert resumed.best_epoch == reference.best_epoch
    for ref, res in zip(
        reference_model.state_dict().values(), resumed_model.state_dict().values(), strict=True
    ):
        assert torch.equal(ref, res)


def test_best_weights_are_restored_at_the_end(tmp_path: Path) -> None:
    """After training, the model holds the best epoch's weights, not the last epoch's."""
    model, result = run_training(tmp_path / "run")
    values = [row["valid_metric"] for row in result.history]
    assert result.best_epoch == int(np.argmin(values))
    best = Checkpointer(tmp_path / "run").load_best()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, best["model"][name])


def scripted_training(checkpoint_dir: Path, values: list[float]) -> tuple[torch.nn.Module, Any]:
    """Train a one-weight model whose validation metric follows a script.

    Each epoch adds 1 to the weight, so the weight identifies the epoch it comes from.

    Args:
        checkpoint_dir: Folder of the checkpoints.
        values: Validation metric returned at each epoch.

    Returns:
        The model and the loop result.
    """
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    calls = {"evaluated": 0}

    def train_one_epoch(epoch: int) -> float:
        """Set the weight to the epoch number + 1.

        Args:
            epoch: Epoch index.

        Returns:
            A dummy loss.
        """
        with torch.no_grad():
            model.weight.fill_(epoch + 1)
        return 0.0

    def evaluate() -> float:
        """Return the scripted metric of the current epoch.

        Returns:
            The metric.
        """
        value = values[int(model.weight.item()) - 1]
        calls["evaluated"] += 1
        return value

    result = train_with_checkpoints(
        model,
        optimizer,
        train_one_epoch,
        evaluate,
        max_epochs=len(values),
        early_stopping=EarlyStopping(patience=2),
        checkpointer=Checkpointer(checkpoint_dir),
    )
    return model, (result, calls["evaluated"])


def test_early_stopping_stops_and_keeps_the_best_epoch(tmp_path: Path) -> None:
    """Metric 5, 3, 4, 4 → stop after epoch 3; the model holds epoch 1 (weight 2)."""
    model, (result, evaluated) = scripted_training(tmp_path, [5.0, 3.0, 4.0, 4.0, 1.0, 1.0])
    assert result.stopped_early and result.epochs_run == 4 and evaluated == 4
    assert result.best_epoch == 1 and result.best_value == 3.0
    assert model.weight.item() == 2.0


def test_finished_training_is_not_retrained(tmp_path: Path) -> None:
    """Calling the loop again after an early stop runs no epoch and restores the best weights."""
    scripted_training(tmp_path, [5.0, 3.0, 4.0, 4.0, 1.0, 1.0])
    model, (result, evaluated) = scripted_training(tmp_path, [5.0, 3.0, 4.0, 4.0, 1.0, 1.0])
    assert evaluated == 0 and result.resumed_from == 3
    assert result.best_epoch == 1 and model.weight.item() == 2.0


def test_invalid_max_epochs_raises(tmp_path: Path) -> None:
    """At least one epoch is required."""
    model = torch.nn.Linear(1, 1)
    with pytest.raises(ValueError):
        train_with_checkpoints(
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            lambda epoch: 0.0,
            lambda: 0.0,
            max_epochs=0,
            early_stopping=EarlyStopping(patience=1),
            checkpointer=Checkpointer(tmp_path),
        )
