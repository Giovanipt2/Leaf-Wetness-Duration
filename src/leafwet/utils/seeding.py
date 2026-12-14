"""Seeding and RNG state capture for reproducible runs.

:func:`seed_everything` seeds Python, NumPy and PyTorch (CPU and every CUDA device) from one
integer. :func:`get_rng_state` / :func:`set_rng_state` snapshot and restore all those generators,
so a checkpoint can resume training with exactly the same random stream.

PyTorch is handled **only if it is already imported** (i.e. the model is a network): this module
never imports it, so GBDT runs do not load PyTorch. On macOS, PyTorch and LightGBM ship two
different OpenMP runtimes that crash when loaded in the same process (DEC-026). Import the model
(e.g. ``get_model_class``) before calling :func:`seed_everything`.
"""

import os
import random
import sys
from types import ModuleType
from typing import Any

import numpy as np

PYTHONHASHSEED_ENV = "PYTHONHASHSEED"
"""Environment variable fixing hash randomisation of child processes (e.g. data workers)."""

STATE_KEYS = ("python", "numpy", "torch", "torch_cuda")
"""Keys of the dictionary returned by :func:`get_rng_state`."""

TORCH_MODULE = "torch"
"""Module name of PyTorch."""


def _loaded_torch() -> ModuleType | None:
    """Return PyTorch if some module already imported it.

    Returns:
        The ``torch`` module, or None if it is not loaded.
    """
    return sys.modules.get(TORCH_MODULE)


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed every random number generator used by the project.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True and PyTorch is loaded, also ask it for deterministic kernels
            (slower; cuDNN benchmarking disabled). Ops without a deterministic version only warn.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    os.environ[PYTHONHASHSEED_ENV] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch = _loaded_torch()
    if torch is None:
        return
    torch.manual_seed(seed)  # Also seeds every CUDA device.
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_rng_state() -> dict[str, Any]:
    """Snapshot the state of every random number generator.

    Returns:
        A dictionary with keys :data:`STATE_KEYS`. ``torch`` is None when PyTorch is not loaded;
        ``torch_cuda`` is an empty list without CUDA. The snapshot can be saved with
        ``torch.save``.
    """
    torch = _loaded_torch()
    cuda_states = torch.cuda.get_rng_state_all() if torch and torch.cuda.is_available() else []
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state() if torch else None,
        "torch_cuda": cuda_states,
    }


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore a snapshot taken by :func:`get_rng_state`.

    CUDA states are restored only when CUDA is available, so a snapshot taken on a GPU machine
    can still be loaded on a CPU-only machine (CPU generators are then restored exactly).

    Args:
        state: Snapshot returned by :func:`get_rng_state`.

    Raises:
        KeyError: If a key of :data:`STATE_KEYS` is missing.
    """
    missing = [key for key in STATE_KEYS if key not in state]
    if missing:
        raise KeyError(f"RNG state is missing keys: {missing}")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch = _loaded_torch()
    if torch is None or state["torch"] is None:
        return
    torch.set_rng_state(state["torch"])
    if state["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
