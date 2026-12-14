"""Epoch loop for networks: early stopping, checkpoints, exact resume, best weights restored.

The model-specific parts (one training epoch, one evaluation) are callables, so every network
(GRU, CNN, Transformer, mixtures…) reuses the same loop:

1. if ``last.pt`` exists, weights, optimizer, scheduler, early stopping, history and **RNG
   states** are restored and training continues at the next epoch, so an interrupted run ends
   exactly as an uninterrupted one;
2. after each epoch, ``best.pt`` is written when the validation metric improves, then
   ``last.pt``;
3. at the end (early stop or ``max_epochs``), the **best weights are loaded back into the
   model**, so the caller always predicts with the best epoch, never the last one (DEC-024).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from leafwet.training.checkpoint import Checkpointer
from leafwet.training.early_stopping import EarlyStopping
from leafwet.utils.seeding import get_rng_state, set_rng_state

EPOCH_KEY = "epoch"
"""History column: epoch index (0-based)."""

TRAIN_LOSS_KEY = "train_loss"
"""History column: training loss of the epoch."""

VALID_METRIC_KEY = "valid_metric"
"""History column: validation metric used for early stopping."""

IMPROVED_KEY = "improved"
"""History column: whether the epoch became the best one."""


@dataclass(frozen=True)
class LoopResult:
    """Outcome of :func:`train_with_checkpoints`.

    Attributes:
        best_epoch: Epoch whose weights are now in the model.
        best_value: Validation metric of that epoch.
        epochs_run: Number of epochs in the history (including those before a resume).
        stopped_early: True if early stopping ended the training before ``max_epochs``.
        resumed_from: Last completed epoch found in ``last.pt``, or None for a fresh start.
        history: One row per epoch.
    """

    best_epoch: int
    best_value: float
    epochs_run: int
    stopped_early: bool
    resumed_from: int | None
    history: tuple[dict[str, Any], ...]


def train_with_checkpoints(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_one_epoch: Callable[[int], float],
    evaluate: Callable[[], float],
    max_epochs: int,
    early_stopping: EarlyStopping,
    checkpointer: Checkpointer,
    scheduler: Any | None = None,
    on_epoch_end: Callable[[dict[str, Any], list[dict[str, Any]]], None] | None = None,
) -> LoopResult:
    """Train with early stopping and checkpoints, resuming if a checkpoint exists.

    Args:
        model: Network to train; holds the best weights when the function returns.
        optimizer: Its optimizer.
        train_one_epoch: Runs one epoch given its index and returns the training loss. All its
            randomness must come from the seeded generators (Python, NumPy, PyTorch).
        evaluate: Returns the validation metric of the current weights (lower is better unless
            ``early_stopping.mode`` is ``"max"``). It must not consume random numbers.
        max_epochs: Maximum number of epochs.
        early_stopping: Early-stopping rule (its state is saved and restored).
        checkpointer: Where ``last.pt`` and ``best.pt`` are written.
        scheduler: Optional learning-rate scheduler, stepped once per epoch.
        on_epoch_end: Optional callback receiving the new history row and the full history
            (e.g. to rewrite ``history.csv`` and log progress).

    Returns:
        The outcome; the model holds the weights of the best epoch.

    Raises:
        ValueError: If ``max_epochs`` < 1.
        RuntimeError: If no epoch could be run (nothing to restore).
    """
    if max_epochs < 1:
        raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")
    history: list[dict[str, Any]] = []
    start_epoch, resumed_from = 0, None
    if checkpointer.has_last():
        state = checkpointer.load_last()
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        early_stopping.load_state_dict(state["early_stopping"])
        history = list(state["history"])
        set_rng_state(state["rng"])
        resumed_from = int(state["epoch"])
        start_epoch = resumed_from + 1

    for epoch in range(start_epoch, max_epochs):
        if early_stopping.should_stop:
            break
        model.train()
        train_loss = float(train_one_epoch(epoch))
        model.eval()
        with torch.no_grad():
            value = float(evaluate())
        if scheduler is not None:
            scheduler.step()
        improved = early_stopping.step(value, epoch)
        row = {
            EPOCH_KEY: epoch,
            TRAIN_LOSS_KEY: train_loss,
            VALID_METRIC_KEY: value,
            IMPROVED_KEY: improved,
        }
        history.append(row)
        if improved:  # best before last: a crash in between only replays this epoch
            checkpointer.save_best({"model": model.state_dict(), "epoch": epoch, "value": value})
        checkpointer.save_last(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "early_stopping": early_stopping.state_dict(),
                "history": history,
                "rng": get_rng_state(),
                "epoch": epoch,
            }
        )
        if on_epoch_end is not None:
            on_epoch_end(row, history)

    if not checkpointer.has_best():
        raise RuntimeError("no epoch was run: there are no weights to restore")
    best = checkpointer.load_best()
    model.load_state_dict(best["model"])
    model.eval()
    return LoopResult(
        best_epoch=int(best["epoch"]),
        best_value=float(best["value"]),
        epochs_run=len(history),
        stopped_early=early_stopping.should_stop,
        resumed_from=resumed_from,
        history=tuple(history),
    )
