"""Tests of the device selection."""

import os

import numpy as np
import pytest
import torch

import leafwet
from leafwet.utils.device import as_float32_tensor, resolve_device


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


def test_float32_tensor_on_the_auto_device() -> None:
    """float64 NumPy values become float32 tensors on the chosen device (MPS has no float64)."""
    device = resolve_device()
    tensor = as_float32_tensor(np.array([[1.0, 2.0]], dtype=np.float64), device)
    assert tensor.dtype == torch.float32 and tensor.device.type == device.type


def test_mps_fallback_is_enabled_by_the_package() -> None:
    """Importing leafwet enables the CPU fallback of unsupported MPS operations."""
    assert os.environ.get(leafwet.MPS_FALLBACK_VARIABLE) == "1"
