"""Tests of seeding and RNG state capture."""

import random

import numpy as np
import pytest
import torch

from leafwet.utils.seeding import STATE_KEYS, get_rng_state, seed_everything, set_rng_state


def draw() -> tuple[float, float, float]:
    """Draw one number from each seeded generator.

    Returns:
        One draw from Python, NumPy and PyTorch.
    """
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_same_seed_gives_same_draws() -> None:
    """Seeding twice with the same value reproduces every generator."""
    seed_everything(123)
    first = draw()
    seed_everything(123)
    assert draw() == first


def test_different_seeds_give_different_draws() -> None:
    """Different seeds change the draws."""
    seed_everything(1)
    first = draw()
    seed_everything(2)
    assert draw() != first


def test_negative_seed_is_rejected() -> None:
    """A negative seed raises ValueError."""
    with pytest.raises(ValueError):
        seed_everything(-1)


def test_state_round_trip_resumes_the_stream() -> None:
    """Restoring a snapshot replays exactly the draws that followed it."""
    seed_everything(7)
    draw()
    state = get_rng_state()
    expected = draw()
    draw()  # Move the generators further away.
    set_rng_state(state)
    assert draw() == expected


def test_state_has_all_keys() -> None:
    """The snapshot exposes every documented generator."""
    assert set(get_rng_state()) == set(STATE_KEYS)


def test_incomplete_state_is_rejected() -> None:
    """A snapshot without a generator raises KeyError."""
    state = get_rng_state()
    del state["numpy"]
    with pytest.raises(KeyError):
        set_rng_state(state)
