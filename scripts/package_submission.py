"""Package the hand-in folder ``submission/`` as the zip file sent to the organisers.

The archive holds one folder, named after the team, with ``model.py`` at its root (the folder that
``run.py --team`` expects). Only the files tracked by git are packaged, so caches and local files
never reach the organisers. Uncommitted changes of ``submission/`` are refused: the archive always
corresponds to a commit.

Usage::

    uv run python scripts/package_submission.py    # writes dist/janaqi_fan_club.zip
"""

import hashlib
import subprocess
import zipfile
from pathlib import Path

from leafwet.utils.paths import resolve_repo_path

SUBMISSION_DIR = Path("submission")
"""Hand-in folder."""

ARCHIVE = Path("dist/janaqi_fan_club.zip")
"""Archive to send (git-ignored); its stem is the name of the folder inside."""

REQUIRED_FILES = ("model.py", "requirements.txt", "README.md", "final_config.json")
"""Files that must be at the root of the packaged folder."""


def git_lines(*arguments: str) -> list[str]:
    """Output lines of a git command run at the repository root.

    Args:
        *arguments: Arguments of ``git``.

    Returns:
        The non-empty output lines.
    """
    command = ["git", "-c", "core.quotepath=off", *arguments]
    result = subprocess.run(
        command, capture_output=True, text=True, check=True, cwd=resolve_repo_path(".")
    )
    return [line for line in result.stdout.splitlines() if line]


def write_archive(files: list[Path], root: Path, archive: Path) -> None:
    """Write files in a zip, under one folder named after the archive.

    Args:
        files: Files to package, all below ``root``.
        root: Folder whose content is packaged.
        archive: Zip file to write (replaced if it exists).

    Raises:
        ValueError: If a required file is missing from the root of the folder.
    """
    names = {file.relative_to(root).as_posix(): file for file in files}
    missing = [name for name in REQUIRED_FILES if name not in names]
    if missing:
        raise ValueError(f"files missing from the hand-in: {missing}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as target:
        for name in sorted(names):
            target.write(names[name], f"{archive.stem}/{name}")


def main() -> None:
    """Package the committed hand-in folder.

    Raises:
        SystemExit: If ``submission/`` has uncommitted changes.
    """
    changes = git_lines("status", "--porcelain", "--", str(SUBMISSION_DIR))
    if changes:
        raise SystemExit(f"commit the changes of {SUBMISSION_DIR}/ first: {changes}")
    files = [resolve_repo_path(name) for name in git_lines("ls-files", "--", str(SUBMISSION_DIR))]
    archive = resolve_repo_path(ARCHIVE)
    write_archive(files, resolve_repo_path(SUBMISSION_DIR), archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()[:12]
    size = archive.stat().st_size / 1024
    commit = git_lines("rev-parse", "--short", "HEAD")[0]
    print(f"wrote {archive} ({len(files)} files, {size:.0f} KiB, sha256 {digest}, commit {commit})")


if __name__ == "__main__":
    main()
