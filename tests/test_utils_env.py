"""Tests of the environment information helpers."""

import json
import subprocess
from pathlib import Path

import pytest

from leafwet.utils.env import environment_info, git_info, machine_info


def test_outside_git_every_field_is_none(tmp_path: Path) -> None:
    """Outside a repository the git info is empty instead of raising."""
    info = git_info(tmp_path)
    assert info.commit is None and info.branch is None and info.dirty is None


def test_inside_git_reports_commit_branch_and_dirty(tmp_path: Path) -> None:
    """In a fresh repository the commit, branch and dirty flag are reported."""

    def git(*args: str) -> None:
        """Run a git command in the temporary repository.

        Args:
            *args: Arguments after ``git``.
        """
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    try:
        git("init", "-b", "main")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "file.txt").write_text("a", encoding="utf-8")
    git("add", "file.txt")
    git("commit", "-m", "init")
    clean = git_info(tmp_path)
    assert clean.commit is not None and len(clean.commit) == 40
    assert clean.branch == "main"
    assert clean.dirty is False
    (tmp_path / "file.txt").write_text("b", encoding="utf-8")
    assert git_info(tmp_path).dirty is True


def test_machine_and_environment_info_are_json_serialisable(tmp_path: Path) -> None:
    """The records can be written to meta.json as is."""
    assert {"python", "torch", "numpy", "cuda_available"} <= set(machine_info())
    info = environment_info(tmp_path)
    assert set(info) == {"git", "machine"}
    json.dumps(info)
