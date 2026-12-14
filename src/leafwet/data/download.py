"""Download and verification of the competition files (``lw download-data``, ``lw verify-data``).

The committed manifest (``configs/data_manifest.json``) lists every expected file with its size
and SHA-256. :func:`download_data`:

1. returns immediately, without network access, if every file of the manifest is already in
   ``data/raw/`` with the right size;
2. otherwise calls ``kagglehub.competition_download`` (which keeps its own cache, so nothing is
   downloaded twice), checks the files against the manifest, and copies only the missing or
   different ones into ``data/raw/``.

Files of ``data/raw/`` that are not in the manifest are removed, so the folder holds exactly
the manifest. Relative paths are anchored at the repository root, so the command behaves the same
from any sub-folder. The manifest is (re)written only after the copy has been verified.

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
from leafwet.utils.paths import resolve_repo_path

logger = get_logger(__name__)

HASH_CHUNK_BYTES = 1 << 20
"""Read size used to hash files (1 MiB)."""

FILES_KEY = "files"
"""Manifest key mapping each relative path to its size and hash."""

COUNTS_KEY = "counts"
"""Manifest key mapping each folder to its number of files."""

MAX_PROBLEMS_IN_ERROR = 5
"""Number of problems quoted in an error message (the rest is summarised by a count)."""

TOKEN_ENV_VARIABLE = "KAGGLE_API_TOKEN"
"""Environment variable holding the Kaggle API token (also read from ``.env``)."""

LEGACY_CREDENTIAL_ENV = ("KAGGLE_USERNAME", "KAGGLE_KEY")
"""Older pair of environment variables also accepted by kagglehub."""

CREDENTIAL_FILES = ("~/.kaggle/access_token", "~/.kaggle/kaggle.json")
"""Credential files also accepted by kagglehub."""

SETUP_HINT = (
    "join the competition on Kaggle, create an API token (Settings -> API) and put it in .env "
    f"as {TOKEN_ENV_VARIABLE}=... (see .env.example)"
)
"""How to fix missing credentials."""


class DataMismatchError(RuntimeError):
    """Raised when the data on disk or on Kaggle does not match the committed manifest."""


class KaggleAccessError(RuntimeError):
    """Raised when no Kaggle credentials are available."""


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
        ``hash mismatch: <path>``, ``unexpected: <path>`` for files absent from the manifest);
        empty when the folder matches.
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
    problems.extend(f"unexpected: {relative}" for relative in _unexpected_files(root, manifest))
    return problems


def _unexpected_files(root: Path, manifest: dict[str, Any]) -> list[str]:
    """List data files of the raw folder that the manifest does not describe.

    Args:
        root: Raw folder.
        manifest: Manifest from :func:`build_manifest`.

    Returns:
        Relative POSIX paths, sorted; empty if the folder does not exist.
    """
    if not root.is_dir():
        return []
    expected = set(manifest[FILES_KEY])
    return [
        relative
        for relative in (path.relative_to(root).as_posix() for path in _data_files(root))
        if relative not in expected
    ]


def _summarise(problems: list[str]) -> str:
    """Quote the first problems and count the others.

    Args:
        problems: Problems from :func:`find_problems`.

    Returns:
        Short text for an error message.
    """
    quoted = "; ".join(problems[:MAX_PROBLEMS_IN_ERROR])
    others = len(problems) - MAX_PROBLEMS_IN_ERROR
    return quoted + (f"; and {others} more" if others > 0 else "")


def _has_credentials() -> bool:
    """Tell whether kagglehub will find Kaggle credentials.

    Returns:
        True if a token or a credential file is available.
    """
    if os.environ.get(TOKEN_ENV_VARIABLE):
        return True
    if all(os.environ.get(name) for name in LEGACY_CREDENTIAL_ENV):
        return True
    return any(Path(name).expanduser().is_file() for name in CREDENTIAL_FILES)


def _needs_copy(destination: Path, expected: dict[str, Any]) -> bool:
    """Tell whether a raw file must be (re)copied.

    Args:
        destination: File in the raw folder.
        expected: Its manifest entry (size and SHA-256).

    Returns:
        True if the file is missing, has another size or another content.
    """
    if not destination.is_file() or destination.stat().st_size != expected["size"]:
        return True
    return sha256_of(destination) != expected["sha256"]


def _fetch_from_kaggle(force: bool) -> Path:
    """Download (or reuse from the kagglehub cache) the competition files.

    Args:
        force: Ask kagglehub to download again even if its cache is complete.

    Returns:
        Folder of the extracted competition files in the kagglehub cache.

    Raises:
        KaggleAccessError: If no Kaggle credentials are available.
    """
    import kagglehub  # Imported lazily: only needed when files are missing.
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    if not _has_credentials():
        raise KaggleAccessError(f"no Kaggle credentials found: {SETUP_HINT}")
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
        raw_dir: Destination folder (git-ignored ``data/raw``); relative paths are anchored at
            the repository root.
        manifest_path: Committed manifest; created from the download if it does not exist.
            Relative paths are anchored at the repository root.
        force: Download again and recopy every file, even if the folder looks complete (also
            repairs files whose content changed but whose size did not).
        update_manifest: Download the latest Kaggle version, accept files that differ from the
            manifest and rewrite it (use only when the organisers published new data).

    Returns:
        What was done.

    Raises:
        DataMismatchError: If the Kaggle files differ from the manifest (and
            ``update_manifest`` is False), or if the copy does not match it afterwards.
        KaggleAccessError: If files must be downloaded but no Kaggle credentials are available.
    """
    raw_root = resolve_repo_path(raw_dir)
    manifest_file = resolve_repo_path(manifest_path)
    manifest = load_manifest(manifest_file)
    up_to_date = manifest is not None and not find_problems(raw_root, manifest)
    if up_to_date and not force and not update_manifest:
        logger.info(
            "all %d files already in %s: nothing to download", len(manifest[FILES_KEY]), raw_root
        )
        return _report(manifest, skipped=True, copied=())

    source = _fetch_from_kaggle(force=force or update_manifest)
    source_manifest = build_manifest(source)
    new_manifest = manifest is None or update_manifest
    if new_manifest:
        manifest = source_manifest
    elif source_manifest[FILES_KEY] != manifest[FILES_KEY]:
        raise DataMismatchError(
            f"the Kaggle files differ from the committed manifest ({manifest_file}); if the "
            "organisers updated the data, rerun with --update-manifest and commit the new manifest"
        )

    copied = []
    for relative, expected in manifest[FILES_KEY].items():
        destination = raw_root / relative
        if force or _needs_copy(destination, expected):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, destination)
            copied.append(relative)
    for relative in _unexpected_files(raw_root, manifest):
        logger.warning("removing %s (not in the manifest)", relative)
        (raw_root / relative).unlink()
    problems = find_problems(raw_root, manifest, check_hash=True)
    if problems:
        raise DataMismatchError(
            f"{raw_root} does not match the manifest after the copy: {_summarise(problems)}"
        )
    if new_manifest:
        atomic_write_json(manifest_file, manifest)
        logger.info("manifest written to %s", manifest_file)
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
