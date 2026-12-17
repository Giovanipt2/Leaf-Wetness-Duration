"""The hand-in archive holds one team folder (``scripts/package_submission.py``)."""

import runpy
import zipfile
from pathlib import Path

import pytest

from leafwet.utils.paths import resolve_repo_path

SCRIPT = runpy.run_path(str(resolve_repo_path("scripts/package_submission.py")))
"""Names defined by the packaging script."""


def make_folder(root: Path, names: tuple[str, ...]) -> list[Path]:
    """Create small files below a folder.

    Args:
        root: Folder to fill.
        names: Relative paths of the files.

    Returns:
        The created files.
    """
    files = [root / name for name in names]
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(file.name, encoding="utf-8")
    return files


def test_archive_has_one_team_folder(tmp_path: Path) -> None:
    """Every file sits under the folder named after the archive, at its relative path."""
    names = (*SCRIPT["REQUIRED_FILES"], "leafwet/kit.py")
    files = make_folder(tmp_path / "submission", names)
    archive = tmp_path / "dist/team.zip"
    SCRIPT["write_archive"](files, tmp_path / "submission", archive)
    with zipfile.ZipFile(archive) as content:
        assert set(content.namelist()) == {f"team/{name}" for name in names}


def test_missing_required_file_is_refused(tmp_path: Path) -> None:
    """A folder without one of the required files is never packaged."""
    files = make_folder(tmp_path, ("model.py",))
    with pytest.raises(ValueError, match="requirements.txt"):
        SCRIPT["write_archive"](files, tmp_path, tmp_path / "team.zip")
