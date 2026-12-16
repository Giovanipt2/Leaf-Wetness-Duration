"""Repository-relative paths, so commands behave the same from any sub-folder.

Default locations such as ``data/raw`` or ``configs/data_manifest.json`` are written relative to
the repository root. :func:`resolve_repo_path` turns them into absolute paths anchored at that
root, whatever the current working directory (e.g. running ``lw`` from ``notebooks/``).
"""

import os
from pathlib import Path

ROOT_ENV = "LEAFWET_ROOT"
"""Environment variable fixing the root (the hand-in folder, which ships its ``configs/``)."""

ROOT_MARKER = "pyproject.toml"
"""File that marks the repository root."""

PACKAGE_MARKER = Path("src") / "leafwet"
"""Folder that must sit next to the marker, so another project's pyproject is never picked."""


def repo_root(start: str | os.PathLike[str] | None = None) -> Path:
    """Find the repository root by walking up from ``start``.

    Args:
        start: Folder to start from. Defaults to the current working directory.

    Returns:
        ``$LEAFWET_ROOT`` when it is set and ``start`` is not given (the code kit); otherwise
        the first folder (``start`` or a parent) containing ``pyproject.toml`` and
        ``src/leafwet``; ``start`` itself if none is found (e.g. outside the repository).
    """
    if start is None and os.environ.get(ROOT_ENV):
        return Path(os.environ[ROOT_ENV]).resolve()
    origin = Path(start if start is not None else Path.cwd()).resolve()
    for folder in (origin, *origin.parents):
        if (folder / ROOT_MARKER).is_file() and (folder / PACKAGE_MARKER).is_dir():
            return folder
    return origin


def resolve_repo_path(
    path: str | os.PathLike[str], start: str | os.PathLike[str] | None = None
) -> Path:
    """Anchor a relative path at the repository root; absolute paths are returned unchanged.

    Args:
        path: Path to resolve.
        start: Folder used to look for the repository root (default: current directory).

    Returns:
        The absolute path.
    """
    candidate = Path(path)
    return candidate if candidate.is_absolute() else repo_root(start) / candidate
