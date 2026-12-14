"""Tests of the early-stopping rule."""

import pytest

from leafwet.training.early_stopping import EarlyStopping


def test_stops_after_patience_epochs_without_improvement() -> None:
    """The best epoch is tracked and the stop happens after ``patience`` bad epochs."""
    stopper = EarlyStopping(patience=2)
    improved = [stopper.step(value, epoch) for epoch, value in enumerate([5.0, 3.0, 4.0, 3.5])]
    assert improved == [True, True, False, False]
    assert stopper.best_epoch == 1 and stopper.best_value == 3.0
    assert stopper.should_stop


def test_min_delta_ignores_tiny_improvements() -> None:
    """An improvement smaller than ``min_delta`` counts as a bad epoch."""
    stopper = EarlyStopping(patience=5, min_delta=0.1)
    stopper.step(3.0, 0)
    assert not stopper.step(2.95, 1)
    assert stopper.step(2.8, 2)


def test_max_mode() -> None:
    """In max mode, higher values are improvements."""
    stopper = EarlyStopping(patience=1, mode="max")
    stopper.step(0.5, 0)
    assert stopper.step(0.7, 1) and not stopper.step(0.6, 2)


def test_state_round_trip() -> None:
    """The state restored from a checkpoint continues the count."""
    stopper = EarlyStopping(patience=3)
    stopper.step(2.0, 0)
    stopper.step(2.5, 1)
    restored = EarlyStopping(patience=3)
    restored.load_state_dict(stopper.state_dict())
    assert restored.bad_epochs == 1 and restored.best_epoch == 0


@pytest.mark.parametrize(
    "kwargs", [{"patience": 0}, {"patience": 1, "min_delta": -1.0}, {"patience": 1, "mode": "up"}]
)
def test_invalid_settings_raise(kwargs: dict[str, object]) -> None:
    """Invalid settings are refused."""
    with pytest.raises(ValueError):
        EarlyStopping(**kwargs)  # type: ignore[arg-type]
