"""Automatic selection of the PyTorch compute device.

The same code runs on the team's T4 container (CUDA), on Apple-silicon laptops (MPS) and on
CPU-only machines, including the organisers' re-run, without any change.
"""

import torch

AUTO = "auto"
"""Device preference that picks the best available backend."""

SUPPORTED_PREFERENCES = (AUTO, "cuda", "mps", "cpu")
"""Values accepted by :func:`resolve_device`."""


def _mps_available() -> bool:
    """Tell whether the Apple Metal (MPS) backend can be used.

    Returns:
        True if PyTorch was built with MPS and the machine supports it.
    """
    return torch.backends.mps.is_built() and torch.backends.mps.is_available()


def resolve_device(preference: str = AUTO) -> torch.device:
    """Return the device to compute on.

    Args:
        preference: ``"auto"`` (CUDA, then MPS, then CPU) or an explicit ``"cuda"``, ``"mps"``
            or ``"cpu"``.

    Returns:
        The selected device.

    Raises:
        ValueError: If ``preference`` is not one of :data:`SUPPORTED_PREFERENCES`.
        RuntimeError: If an explicit accelerator is requested but not available.
    """
    if preference not in SUPPORTED_PREFERENCES:
        raise ValueError(f"device must be one of {SUPPORTED_PREFERENCES}, got {preference!r}")
    if preference == AUTO:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if preference == "mps" and not _mps_available():
        raise RuntimeError("MPS was requested but is not available")
    return torch.device(preference)
