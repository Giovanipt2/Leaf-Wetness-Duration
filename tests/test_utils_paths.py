"""Tests of the repository-relative path helpers."""

from pathlib import Path

from leafwet.utils.paths import repo_root, resolve_repo_path

REPO_ROOT = Path(__file__).resolve().parents[1]
"""Root of this repository."""


def test_root_is_found_from_a_sub_folder() -> None:
    """Walking up from ``tests/`` finds the repository root."""
    assert repo_root(REPO_ROOT / "tests") == REPO_ROOT


def test_outside_a_repository_the_start_folder_is_returned(tmp_path: Path) -> None:
    """Without marker files, the start folder is used."""
    assert repo_root(tmp_path) == tmp_path.resolve()


def test_relative_paths_are_anchored_at_the_root() -> None:
    """A relative default such as ``data/raw`` resolves under the root from any sub-folder."""
    assert resolve_repo_path("data/raw", start=REPO_ROOT / "src") == REPO_ROOT / "data" / "raw"


def test_absolute_paths_are_unchanged(tmp_path: Path) -> None:
    """Absolute paths are returned as given."""
    assert resolve_repo_path(tmp_path) == tmp_path
