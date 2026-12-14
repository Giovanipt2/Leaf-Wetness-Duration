"""Tests of the device selection."""

import pytest
import torch

from leafwet.utils.device import resolve_device


def test_auto_returns_a_usable_device() -> None:
    """The automatic choice is a device on which a tensor can be created."""
    device = resolve_device()
    assert device.type in {"cuda", "mps", "cpu"}
    assert torch.zeros(1, device=device).device.type == device.type


def test_cpu_is_always_available() -> None:
    """An explicit CPU request always succeeds."""
    assert resolve_device("cpu") == torch.device("cpu")


def test_unknown_preference_is_rejected() -> None:
    """An unknown device name raises ValueError."""
    with pytest.raises(ValueError):
        resolve_device("tpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available on this machine")
def test_missing_cuda_raises() -> None:
    """Requesting CUDA on a machine without it raises RuntimeError."""
    with pytest.raises(RuntimeError):
        resolve_device("cuda")
