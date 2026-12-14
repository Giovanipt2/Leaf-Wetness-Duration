"""Atomic ``last`` / ``best`` checkpoints for networks.

``last.pt`` is rewritten after every epoch and holds everything needed to resume exactly
(weights, optimizer, scheduler, early-stopping state, history, RNG states). ``best.pt`` holds the
weights of the best validation epoch; it is the model used for prediction (DEC-024).
"""

import os
from pathlib import Path
from typing import Any

import torch

from leafwet.utils.io import atomic_path

LAST_FILE = "last.pt"
"""Checkpoint of the latest finished epoch (for resuming)."""

BEST_FILE = "best.pt"
"""Checkpoint of the best validation epoch (for predicting)."""


class Checkpointer:
    """Save and load the checkpoints of one training.

    Attributes:
        directory: Folder of the checkpoints (e.g. ``<run>/checkpoints/fold_0``).
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        """Create a checkpointer.

        Args:
            directory: Folder of the checkpoints; created on first save.
        """
        self.directory = Path(directory)

    @property
    def last_path(self) -> Path:
        """Path of ``last.pt``."""
        return self.directory / LAST_FILE

    @property
    def best_path(self) -> Path:
        """Path of ``best.pt``."""
        return self.directory / BEST_FILE

    @staticmethod
    def _save(state: dict[str, Any], path: Path) -> None:
        """Save a state atomically.

        Args:
            state: Objects to save.
            path: Destination.
        """
        with atomic_path(path) as tmp_path:
            torch.save(state, tmp_path)

    @staticmethod
    def _load(path: Path) -> dict[str, Any]:
        """Load a checkpoint written by this class.

        ``weights_only=False`` is required because RNG states contain NumPy objects; it is safe
        here since the files are produced by our own runs, never downloaded.

        Args:
            path: Checkpoint file.

        Returns:
            The saved state (tensors on CPU).
        """
        return torch.load(path, map_location="cpu", weights_only=False)

    def save_last(self, state: dict[str, Any]) -> None:
        """Overwrite ``last.pt``.

        Args:
            state: Full training state.
        """
        self._save(state, self.last_path)

    def save_best(self, state: dict[str, Any]) -> None:
        """Overwrite ``best.pt``.

        Args:
            state: Weights and epoch of the best validation epoch.
        """
        self._save(state, self.best_path)

    def has_last(self) -> bool:
        """Tell whether a resumable checkpoint exists.

        Returns:
            True if ``last.pt`` exists.
        """
        return self.last_path.is_file()

    def has_best(self) -> bool:
        """Tell whether a best checkpoint exists.

        Returns:
            True if ``best.pt`` exists.
        """
        return self.best_path.is_file()

    def load_last(self) -> dict[str, Any]:
        """Load ``last.pt``.

        Returns:
            The full training state.
        """
        return self._load(self.last_path)

    def load_best(self) -> dict[str, Any]:
        """Load ``best.pt``.

        Returns:
            Weights and epoch of the best validation epoch.
        """
        return self._load(self.best_path)
