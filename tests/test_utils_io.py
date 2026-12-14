"""Tests of the atomic write helpers."""

import os
from pathlib import Path

import pytest

from leafwet.utils.io import (
    TMP_SUFFIX,
    atomic_path,
    atomic_write_json,
    atomic_write_text,
    read_json,
)


def leftover_tmp_files(folder: Path) -> list[Path]:
    """List temporary files left in a folder.

    Args:
        folder: Folder to inspect.

    Returns:
        Paths ending with the temporary suffix.
    """
    return [path for path in folder.iterdir() if path.name.endswith(TMP_SUFFIX)]


def test_json_round_trip_creates_parent_folders(tmp_path: Path) -> None:
    """JSON is written in nested new folders and read back unchanged."""
    target = tmp_path / "a" / "b" / "meta.json"
    payload = {"seed": 0, "name": "baseline", "values": [1.5, 2.0]}
    atomic_write_json(target, payload)
    assert read_json(target) == payload
    assert leftover_tmp_files(target.parent) == []


def test_json_output_is_deterministic(tmp_path: Path) -> None:
    """The same payload produces the same bytes whatever the key order."""
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    atomic_write_json(first, {"b": 1, "a": 2})
    atomic_write_json(second, {"a": 2, "b": 1})
    assert first.read_bytes() == second.read_bytes()


def test_overwrite_replaces_content(tmp_path: Path) -> None:
    """Writing twice keeps only the second content."""
    target = tmp_path / "file.txt"
    atomic_write_text(target, "old")
    atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "new"


def test_failure_keeps_previous_file_and_cleans_up(tmp_path: Path) -> None:
    """An exception during the write leaves the old file intact and no temporary file."""
    target = tmp_path / "file.txt"
    atomic_write_text(target, "original")
    with pytest.raises(RuntimeError), atomic_path(target) as tmp:
        tmp.write_text("partial", encoding="utf-8")
        raise RuntimeError("crash in the middle of the write")
    assert target.read_text(encoding="utf-8") == "original"
    assert leftover_tmp_files(tmp_path) == []


def test_unserialisable_json_writes_nothing(tmp_path: Path) -> None:
    """A payload that is not JSON-serialisable raises before creating the file."""
    target = tmp_path / "bad.json"
    with pytest.raises(TypeError):
        atomic_write_json(target, {"value": object()})
    assert not target.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_written_file_follows_umask(tmp_path: Path) -> None:
    """Artefacts get the usual umask-based permissions, not the 0600 of temporary files."""
    target = atomic_write_text(tmp_path / "file.txt", "x")
    mask = os.umask(0)
    os.umask(mask)
    assert target.stat().st_mode & 0o777 == 0o666 & ~mask
