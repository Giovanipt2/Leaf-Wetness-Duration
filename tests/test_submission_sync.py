"""The hand-in copy of the package must match the harness (``scripts/build_submission.py``)."""

import filecmp
from pathlib import Path

import pytest

from leafwet.kit import SPEC_FILE, load_kit_spec
from leafwet.utils.paths import resolve_repo_path

SOURCE = resolve_repo_path("src/leafwet")
"""Harness package."""

SUBMISSION = resolve_repo_path("submission")
"""Hand-in folder."""


def python_files(root: Path) -> set[Path]:
    """Relative paths of the Python files of a package (caches excluded)."""
    return {p.relative_to(root) for p in root.rglob("*.py") if "__pycache__" not in p.parts}


@pytest.mark.skipif(not (SUBMISSION / "leafwet").is_dir(), reason="hand-in not built")
def test_vendored_package_matches_the_harness() -> None:
    """Same files, same bytes: rebuild with scripts/build_submission.py after any code change."""
    source, vendored = python_files(SOURCE), python_files(SUBMISSION / "leafwet")
    assert source == vendored
    stale = [
        str(p)
        for p in source
        if not filecmp.cmp(SOURCE / p, SUBMISSION / "leafwet" / p, shallow=False)
    ]
    assert not stale, f"stale hand-in copies: {stale}"


@pytest.mark.skipif(not (SUBMISSION / SPEC_FILE).is_file(), reason="hand-in not built")
def test_specification_is_readable() -> None:
    """The generated specification loads and every member has runs and a weight."""
    spec = load_kit_spec(SUBMISSION / SPEC_FILE)
    assert spec.members and abs(sum(spec.weights.values()) - 1.0) < 1e-9
