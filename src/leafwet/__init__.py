"""Research harness for daily leaf wetness duration (Hackathon 2026, IMT Mines Alès / INRAE).

The package hosts the shared code used by the whole team: data loading with leakage guards,
common cross-validation folds, metrics, model registry, training and run bookkeeping. It is
exposed on the command line as ``lw`` (see :mod:`leafwet.cli`).

Importing the package sets ``PYTORCH_ENABLE_MPS_FALLBACK=1`` (unless already set): on Apple
silicon an operation that the MPS backend lacks then runs on the CPU instead of failing. It is
set here because every model module is imported after the package, before it imports PyTorch
(DEC-051).

Attributes:
    __version__: Installed version of the ``leaf-wetness-duration`` distribution.
"""

import os
from importlib.metadata import PackageNotFoundError, version

MPS_FALLBACK_VARIABLE = "PYTORCH_ENABLE_MPS_FALLBACK"
"""Environment variable letting PyTorch run unsupported MPS operations on the CPU."""

os.environ.setdefault(MPS_FALLBACK_VARIABLE, "1")

DISTRIBUTION_NAME = "leaf-wetness-duration"
"""Name of the distribution declared in ``pyproject.toml``."""

try:
    __version__ = version(DISTRIBUTION_NAME)
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0+unknown"

__all__ = ["DISTRIBUTION_NAME", "MPS_FALLBACK_VARIABLE", "__version__"]
