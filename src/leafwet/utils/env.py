"""Environment information recorded in every run's ``meta.json``.

Captures the git state of the code (commit, branch, uncommitted changes) and the machine it ran
on, so any result can be traced back to the exact code and hardware that produced it.
"""

import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

GIT_TIMEOUT_S = 10
"""Maximum time allowed for one git command."""


@dataclass(frozen=True)
class GitInfo:
    """Git state of the working tree.

    Attributes:
        commit: Full hash of ``HEAD``, or None outside a git repository.
        branch: Current branch name (``"HEAD"`` when detached), or None outside a repository.
        dirty: True if tracked files have uncommitted changes; None outside a repository.
    """

    commit: str | None
    branch: str | None
    dirty: bool | None


def _run_git(args: list[str], cwd: Path) -> str | None:
    """Run a git command and return its stripped output.

    Args:
        args: Arguments after ``git``.
        cwd: Folder the command runs in.

    Returns:
        The standard output, or None if git is missing or the command fails.
    """
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_info(cwd: str | os.PathLike[str] | None = None) -> GitInfo:
    """Describe the git state of the repository containing ``cwd``.

    Never raises: outside a repository (e.g. the organisers' copy of ``submission/``) every
    field is None.

    Args:
        cwd: Any folder inside the repository. Defaults to the current working directory.

    Returns:
        The git state.
    """
    folder = Path(cwd) if cwd is not None else Path.cwd()
    commit = _run_git(["rev-parse", "HEAD"], folder)
    if commit is None:
        return GitInfo(commit=None, branch=None, dirty=None)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], folder)
    status = _run_git(["status", "--porcelain", "--untracked-files=no"], folder)
    dirty = None if status is None else bool(status)
    return GitInfo(commit=commit, branch=branch, dirty=dirty)


def machine_info() -> dict[str, Any]:
    """Describe the machine and the main library versions.

    PyTorch is never imported here (DEC-026): its version comes from the package metadata, and
    CUDA is reported only when a network already loaded PyTorch (None otherwise).

    Returns:
        JSON-serialisable dictionary with host, OS, Python, CPU count, NumPy and PyTorch
        versions, the CUDA availability and device name, and the MPS availability (None when
        PyTorch is not loaded, e.g. a GBDT run).
    """
    torch = sys.modules.get("torch")
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        torch_version = None
    cuda_available = bool(torch.cuda.is_available()) if torch is not None else None
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "torch": torch_version,
        "cuda_available": cuda_available,
        "cuda_device": torch.cuda.get_device_name(0)
        if torch is not None and cuda_available
        else None,
        "mps_available": bool(torch.backends.mps.is_available()) if torch is not None else None,
    }


def environment_info(cwd: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Combine git and machine information into one JSON-serialisable record.

    Args:
        cwd: Any folder inside the repository. Defaults to the current working directory.

    Returns:
        Dictionary with keys ``git`` and ``machine``.
    """
    return {"git": asdict(git_info(cwd)), "machine": machine_info()}
