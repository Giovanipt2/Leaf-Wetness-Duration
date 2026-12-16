"""Atomic file writes: an artefact is either fully written or not there at all.

Every artefact of the harness (run metadata, metrics, predictions, folds, checkpoints) is written
through these helpers. The content goes to a temporary file in the destination folder, is flushed
and fsynced, then moved over the destination with :func:`os.replace`, which is atomic on POSIX
and Windows. An interrupted run therefore never leaves a half-written file behind.

Example:
    Write JSON, or hand a temporary path to a third-party writer::

        atomic_write_json(run_dir / "meta.json", {"seed": 0})
        with atomic_path(run_dir / "oof" / "predictions.parquet") as tmp:
            frame.to_parquet(tmp)
"""

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

TEXT_ENCODING = "utf-8"
"""Encoding of every text artefact."""

JSON_INDENT = 2
"""Indentation of JSON artefacts (human-readable, stable diffs)."""

TMP_SUFFIX = ".tmp"
"""Suffix of the temporary files created next to the destination."""

DEFAULT_FILE_MODE = 0o666
"""Permissions requested for new files before the process umask is applied."""


def _current_umask() -> int:
    """Read the process umask without changing it.

    Returns:
        The umask bits.
    """
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _fsync_directory(directory: Path) -> None:
    """Flush a directory entry to disk so a completed rename survives a crash.

    Args:
        directory: Folder whose entries must be persisted.
    """
    if os.name != "posix":  # Directories cannot be opened for fsync on Windows.
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def atomic_path(destination: str | os.PathLike[str]) -> Iterator[Path]:
    """Yield a temporary path that replaces ``destination`` when the block succeeds.

    Use it with writers that need a file path (pandas, torch, matplotlib). Parent folders are
    created. If the block raises, the temporary file is removed and ``destination`` is untouched.

    Args:
        destination: Final path of the artefact.

    Yields:
        Path of an empty temporary file in the same folder as ``destination``.

    Raises:
        Exception: Any exception raised inside the block is propagated after cleanup.
    """
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=TMP_SUFFIX)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        yield tmp_path
        with tmp_path.open("rb+") as handle:
            os.fsync(handle.fileno())
        # mkstemp creates 0600 files; give the artefact the usual permissions instead.
        tmp_path.chmod(DEFAULT_FILE_MODE & ~_current_umask())
        os.replace(tmp_path, target)
        _fsync_directory(target.parent)
    finally:
        tmp_path.unlink(missing_ok=True)


def atomic_write_bytes(destination: str | os.PathLike[str], data: bytes) -> Path:
    """Write bytes atomically.

    Args:
        destination: Final path of the file.
        data: Content to write.

    Returns:
        The destination path.
    """
    with atomic_path(destination) as tmp_path:
        tmp_path.write_bytes(data)
    return Path(destination)


def atomic_write_text(destination: str | os.PathLike[str], text: str) -> Path:
    """Write UTF-8 text atomically.

    Args:
        destination: Final path of the file.
        text: Content to write.

    Returns:
        The destination path.
    """
    return atomic_write_bytes(destination, text.encode(TEXT_ENCODING))


def atomic_write_json(destination: str | os.PathLike[str], payload: Any) -> Path:
    """Serialise a JSON-compatible object and write it atomically.

    Keys are sorted so the same payload always produces the same bytes.

    Args:
        destination: Final path of the file.
        payload: JSON-serialisable object.

    Returns:
        The destination path.

    Raises:
        TypeError: If ``payload`` is not JSON-serialisable (nothing is written).
    """
    text = json.dumps(payload, indent=JSON_INDENT, sort_keys=True, ensure_ascii=False)
    return atomic_write_text(destination, text + "\n")


def read_json(source: str | os.PathLike[str]) -> Any:
    """Read a JSON file written by :func:`atomic_write_json`.

    Args:
        source: Path of the file.

    Returns:
        The decoded object.
    """
    return json.loads(Path(source).read_text(encoding=TEXT_ENCODING))
