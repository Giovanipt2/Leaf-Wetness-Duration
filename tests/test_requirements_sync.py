"""Guard that ``requirements.txt`` mirrors the runtime dependencies locked in ``uv.lock``."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
"""Root of the repository (parent of the ``tests`` folder)."""

REQUIREMENTS_FILE = REPO_ROOT / "requirements.txt"
"""Generated requirements file checked against the lock file."""

EXPORT_COMMAND = (
    "uv",
    "export",
    "--frozen",
    "--no-dev",
    "--no-hashes",
    "--no-emit-project",
    "--no-header",
)
"""Same export as ``scripts/export_requirements.sh``, written to stdout without header."""


def requirement_lines(text: str) -> list[str]:
    """Keep only the requirement specifiers of a requirements file.

    Args:
        text: Content of a requirements file.

    Returns:
        The non-empty lines that are not comments, stripped of surrounding whitespace.
    """
    stripped = (line.strip() for line in text.splitlines())
    return [line for line in stripped if line and not line.startswith("#")]


def test_requirement_lines_drops_comments_and_blanks() -> None:
    """Comments (also indented ones) and blank lines are ignored."""
    text = "# header\n\nnumpy==2.0.0\n    # via pandas\npandas==2.2.0\n"
    assert requirement_lines(text) == ["numpy==2.0.0", "pandas==2.2.0"]


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_requirements_file_matches_uv_lock() -> None:
    """``requirements.txt`` lists exactly the runtime pins exported from ``uv.lock``."""
    exported = subprocess.run(
        EXPORT_COMMAND, cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout
    expected = requirement_lines(exported)
    actual = requirement_lines(REQUIREMENTS_FILE.read_text(encoding="utf-8"))
    assert actual == expected, "requirements.txt is stale: run scripts/export_requirements.sh"
