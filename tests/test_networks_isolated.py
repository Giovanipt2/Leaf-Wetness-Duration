"""Run the PyTorch tests in a child process on macOS (DEC-026)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import ISOLATE_NETWORK_TESTS, NETWORK_TESTS_DIR, NETWORK_TESTS_ENV

REPO_ROOT = Path(__file__).resolve().parents[1]
"""Root of the repository."""


@pytest.mark.skipif(not ISOLATE_NETWORK_TESTS, reason="network tests run in this session")
def test_network_tests_pass_in_a_separate_process() -> None:
    """``tests/networks`` passes in its own pytest process (no LightGBM loaded there)."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"tests/{NETWORK_TESTS_DIR}",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, NETWORK_TESTS_ENV: "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
