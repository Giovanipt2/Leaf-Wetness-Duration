"""Early stopping on a validation metric, with a state that survives a resume."""

from dataclasses import dataclass
from typing import Any

MINIMIZE = "min"
"""Lower is better (e.g. MAE)."""

MAXIMIZE = "max"
"""Higher is better."""


@dataclass
class EarlyStopping:
    """Stop training when the validation metric has not improved for ``patience`` epochs.

    Attributes:
        patience: Number of epochs without improvement tolerated before stopping.
        min_delta: Minimum change that counts as an improvement.
        mode: ``"min"`` or ``"max"``.
        best_value: Best metric seen so far (None before the first epoch).
        best_epoch: Epoch of ``best_value``.
        bad_epochs: Consecutive epochs without improvement.
    """

    patience: int
    min_delta: float = 0.0
    mode: str = MINIMIZE
    best_value: float | None = None
    best_epoch: int | None = None
    bad_epochs: int = 0

    def __post_init__(self) -> None:
        """Validate the settings.

        Raises:
            ValueError: If ``patience`` < 1, ``min_delta`` < 0 or ``mode`` is unknown.
        """
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        if self.min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {self.min_delta}")
        if self.mode not in (MINIMIZE, MAXIMIZE):
            raise ValueError(f"mode must be '{MINIMIZE}' or '{MAXIMIZE}', got {self.mode!r}")

    def _is_improvement(self, value: float) -> bool:
        """Compare a value with the best one.

        Args:
            value: New metric value.

        Returns:
            True if it beats the best value by more than ``min_delta``.
        """
        if self.best_value is None:
            return True
        if self.mode == MINIMIZE:
            return value < self.best_value - self.min_delta
        return value > self.best_value + self.min_delta

    def step(self, value: float, epoch: int) -> bool:
        """Record the metric of an epoch.

        Args:
            value: Validation metric of the epoch.
            epoch: Epoch index.

        Returns:
            True if this epoch is the new best (its weights should be saved as ``best``).
        """
        if self._is_improvement(value):
            self.best_value, self.best_epoch, self.bad_epochs = float(value), int(epoch), 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        """True once ``patience`` epochs in a row brought no improvement."""
        return self.bad_epochs >= self.patience

    def state_dict(self) -> dict[str, Any]:
        """State to store in a checkpoint.

        Returns:
            Plain dictionary.
        """
        return {
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the state saved by :meth:`state_dict`.

        Args:
            state: Saved state.
        """
        self.best_value = state["best_value"]
        self.best_epoch = state["best_epoch"]
        self.bad_epochs = int(state["bad_epochs"])
