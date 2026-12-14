"""Research harness for daily leaf wetness duration (Hackathon 2026, IMT Mines Alès / INRAE).

The package hosts the shared code used by the whole team: data loading with leakage guards,
common cross-validation folds, metrics, model registry, training and run bookkeeping. It is
exposed on the command line as ``lw`` (see :mod:`leafwet.cli`).

Attributes:
    __version__: Installed version of the ``leaf-wetness-duration`` distribution.
"""

from importlib.metadata import PackageNotFoundError, version

DISTRIBUTION_NAME = "leaf-wetness-duration"
"""Name of the distribution declared in ``pyproject.toml``."""

try:
    __version__ = version(DISTRIBUTION_NAME)
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0+unknown"

__all__ = ["DISTRIBUTION_NAME", "__version__"]
