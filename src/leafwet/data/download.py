"""Download and verification of the competition files (``lw download-data``, ``lw verify-data``).

The committed manifest (``configs/data_manifest.json``) lists every expected file with its size
and SHA-256. :func:`download_data`:

1. returns immediately, without network access, if every file of the manifest is already in
   ``data/raw/`` with the right size;
2. otherwise calls ``kagglehub.competition_download`` (which keeps its own cache, so nothing is
   downloaded twice), checks the files against the manifest, and copies only the missing or
   different ones into ``data/raw/``.

The Kaggle API token is read from the environment, or from the git-ignored ``.env`` file
(``KAGGLE_API_TOKEN``, see ``.env.example``). If no manifest exists yet, the first download
creates it (DEC-013).
"""

import hashlib
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from leafwet.data.constants import COMPETITION_SLUG, DEFAULT_RAW_DIR, MANIFEST_PATH
from leafwet.utils.io import atomic_write_json, read_json
from leafwet.utils.log import get_logger

logger = get_logger(__name__)

HASH_CHUNK_BYTES = 1 << 20
"""Read size used to hash files (1 MiB)."""

FILES_KEY = "files"
"""Manifest key mapping each relative path to its size and hash."""

COUNTS_KEY = "counts"
"""Manifest key mapping each folder to its number of files."""


class DataMismatchError(RuntimeError):
    """Raised when the data on disk or on Kaggle does not match the committed manifest."""


@dataclass(frozen=True)
class DownloadReport:
    """Outcome of :func:`download_data`.

    Attributes:
        skipped: True if every file was already present (no Kaggle call).
        copied: Relative paths copied into the raw folder.
        total_files: Number of files in the manifest.
        total_bytes: Total size of the files in the manifest.
    """

    skipped: bool
    copied: tuple[str, ...]
    total_files: int
    total_bytes: int


def sha256_of(path: Path) -> str:
    """Hash a file.

    Args:
        path: File to hash.

    Returns:
        Hex digest of the SHA-256 of the file content.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _data_files(folder: Path) -> list[Path]:
    """List the data files below a folder, ignoring hidden files (e.g. ``.DS_Store``).

    Args:
        folder: Root folder.

    Returns:
        Sorted file paths.
    """
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(folder).parts)
    )


def build_manifest(folder: str | os.PathLike[str]) -> dict[str, Any]:
    """Describe every data file of a folder.

    Args:
        folder: Root of the competition files.

    Returns:
        Manifest with the competition slug, ``files`` (relative POSIX path → size and SHA-256)
        and ``counts`` (folder → number of files).
    """
    root = Path(folder)
    files = {
        path.relative_to(root).as_posix(): {"size": path.stat().st_size, "sha256": sha256_of(path)}
        for path in _data_files(root)
    }
    counts = Counter(str(Path(relative).parent.as_posix()) for relative in files)
    return {
        "competition": COMPETITION_SLUG,
        FILES_KEY: files,
        COUNTS_KEY: dict(sorted(counts.items())),
    }


def load_manifest(path: str | os.PathLike[str] = MANIFEST_PATH) -> dict[str, Any] | None:
    """Read the committed manifest.

    Args:
        path: Manifest file.

    Returns:
        The manifest, or None if the file does not exist.
    """
    return read_json(path) if Path(path).exists() else None


def find_problems(
    raw_dir: str | os.PathLike[str], manifest: dict[str, Any], check_hash: bool = False
) -> list[str]:
    """Compare the raw folder with the manifest.

    Args:
        raw_dir: Folder with the competition files.
        manifest: Manifest from :func:`build_manifest`.
        check_hash: Also compare SHA-256 hashes (slower; sizes are always compared).

    Returns:
        Human-readable problems (``missing: <path>``, ``size mismatch: <path>``,
        ``hash mismatch: <path>``); empty when the folder matches.
    """
    root = Path(raw_dir)
    problems = []
    for relative, expected in manifest[FILES_KEY].items():
        path = root / relative
        if not path.is_file():
            problems.append(f"missing: {relative}")
        elif path.stat().st_size != expected["size"]:
            problems.append(f"size mismatch: {relative}")
        elif check_hash and sha256_of(path) != expected["sha256"]:
            problems.append(f"hash mismatch: {relative}")
    return problems


def _fetch_from_kaggle(force: bool) -> Path:
    """Download (or reuse from the kagglehub cache) the competition files.

    Args:
        force: Ask kagglehub to download again even if its cache is complete.

    Returns:
        Folder of the extracted competition files in the kagglehub cache.
    """
    import kagglehub  # Imported lazily: only needed when files are missing.
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    logger.info("fetching '%s' with kagglehub", COMPETITION_SLUG)
    return Path(kagglehub.competition_download(COMPETITION_SLUG, force_download=force))


def download_data(
    raw_dir: str | os.PathLike[str] = DEFAULT_RAW_DIR,
    manifest_path: str | os.PathLike[str] = MANIFEST_PATH,
    force: bool = False,
    update_manifest: bool = False,
) -> DownloadReport:
    """Make ``raw_dir`` contain exactly the files of the manifest, downloading only if needed.

    Args:
        raw_dir: Destination folder (git-ignored ``data/raw``).
        manifest_path: Committed manifest; created from the download if it does not exist.
        force: Download again and overwrite every file, even if the folder looks complete.
        update_manifest: Accept files that differ from the manifest and rewrite it (use only
            when the organisers have published a new version of the data).

    Returns:
        What was done.

    Raises:
        DataMismatchError: If the Kaggle files differ from the manifest (and
            ``update_manifest`` is False), or if the copy does not match it afterwards.
    """
    raw_root = Path(raw_dir)
    manifest = load_manifest(manifest_path)
    if manifest is not None and not force and not find_problems(raw_root, manifest):
        logger.info(
            "all %d files already in %s: nothing to download", len(manifest[FILES_KEY]), raw_root
        )
        return _report(manifest, skipped=True, copied=())

    source = _fetch_from_kaggle(force)
    source_manifest = build_manifest(source)
    if manifest is None or update_manifest:
        atomic_write_json(manifest_path, source_manifest)
        logger.info("manifest written to %s", manifest_path)
        manifest = source_manifest
    elif source_manifest[FILES_KEY] != manifest[FILES_KEY]:
        raise DataMismatchError(
            "the Kaggle files differ from the committed manifest "
            f"({manifest_path}); if the organisers updated the data, rerun with "
            "--update-manifest and commit the new manifest"
        )

    copied = []
    for relative, expected in manifest[FILES_KEY].items():
        destination = raw_root / relative
        if force or not destination.is_file() or destination.stat().st_size != expected["size"]:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, destination)
            copied.append(relative)
    problems = find_problems(raw_root, manifest, check_hash=True)
    if problems:
        raise DataMismatchError(f"{raw_root} does not match the manifest: {problems[:5]}")
    logger.info("copied %d files into %s", len(copied), raw_root)
    return _report(manifest, skipped=False, copied=tuple(copied))


def _report(manifest: dict[str, Any], skipped: bool, copied: tuple[str, ...]) -> DownloadReport:
    """Build the report of a download.

    Args:
        manifest: Manifest the raw folder now matches.
        skipped: Whether Kaggle was not contacted.
        copied: Files copied during this call.

    Returns:
        The report.
    """
    files = manifest[FILES_KEY]
    return DownloadReport(
        skipped=skipped,
        copied=copied,
        total_files=len(files),
        total_bytes=sum(entry["size"] for entry in files.values()),
    )
