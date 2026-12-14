"""Tests of the manifest and of the skip/copy logic of the download (no network)."""

from pathlib import Path

import pytest

from leafwet.data import download
from leafwet.data.download import (
    DataMismatchError,
    KaggleAccessError,
    build_manifest,
    download_data,
    find_problems,
    load_manifest,
)
from leafwet.utils.io import atomic_write_json


@pytest.fixture
def kaggle_cache(tmp_path: Path) -> Path:
    """Create a fake kagglehub cache folder with a few files.

    Args:
        tmp_path: Temporary folder provided by pytest.

    Returns:
        The fake cache folder.
    """
    cache = tmp_path / "cache"
    (cache / "train" / "daily").mkdir(parents=True)
    (cache / "train" / "stations.csv").write_text("station_id\n1\n", encoding="utf-8")
    (cache / "train" / "daily" / "1.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (cache / ".DS_Store").write_text("junk", encoding="utf-8")
    return cache


@pytest.fixture
def fake_kaggle(monkeypatch: pytest.MonkeyPatch, kaggle_cache: Path) -> list[bool]:
    """Replace the Kaggle download by the fake cache and record each call.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        kaggle_cache: Fake cache folder.

    Returns:
        List that receives one entry per Kaggle call.
    """
    calls: list[bool] = []

    def fetch(force: bool) -> Path:
        """Pretend to download.

        Args:
            force: Forwarded flag.

        Returns:
            The fake cache folder.
        """
        calls.append(force)
        return kaggle_cache

    monkeypatch.setattr(download, "_fetch_from_kaggle", fetch)
    return calls


def test_manifest_lists_files_and_ignores_hidden_ones(kaggle_cache: Path) -> None:
    """The manifest has every data file with size, hash and folder counts."""
    manifest = build_manifest(kaggle_cache)
    assert set(manifest["files"]) == {"train/stations.csv", "train/daily/1.csv"}
    assert manifest["counts"] == {"train": 1, "train/daily": 1}
    assert manifest["files"]["train/daily/1.csv"]["size"] == len("a,b\n1,2\n")


def test_first_download_creates_manifest_and_copies(
    tmp_path: Path, fake_kaggle: list[bool]
) -> None:
    """Without manifest, the download writes it and copies every file."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    report = download_data(raw, manifest_path)
    assert manifest_path.exists() and not report.skipped
    assert sorted(report.copied) == ["train/daily/1.csv", "train/stations.csv"]
    assert (raw / "train" / "daily" / "1.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_complete_folder_skips_kaggle(tmp_path: Path, fake_kaggle: list[bool]) -> None:
    """A second run finds everything in place and does not call Kaggle."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    download_data(raw, manifest_path)
    report = download_data(raw, manifest_path)
    assert report.skipped and report.copied == ()
    assert len(fake_kaggle) == 1


def test_only_missing_files_are_copied(tmp_path: Path, fake_kaggle: list[bool]) -> None:
    """After deleting one file, only that file is copied again."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    download_data(raw, manifest_path)
    (raw / "train" / "stations.csv").unlink()
    report = download_data(raw, manifest_path)
    assert report.copied == ("train/stations.csv",)


def test_changed_kaggle_files_raise_unless_manifest_update(
    tmp_path: Path, kaggle_cache: Path, fake_kaggle: list[bool]
) -> None:
    """Kaggle files that differ from the manifest stop the download, unless explicitly accepted."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    atomic_write_json(manifest_path, build_manifest(kaggle_cache))
    (kaggle_cache / "train" / "stations.csv").write_text("station_id\n1\n2\n", encoding="utf-8")
    with pytest.raises(DataMismatchError):
        download_data(raw, manifest_path)
    report = download_data(raw, manifest_path, update_manifest=True)
    assert not report.skipped
    assert find_problems(raw, build_manifest(kaggle_cache), check_hash=True) == []


def test_find_problems_reports_missing_size_and_hash(tmp_path: Path, kaggle_cache: Path) -> None:
    """Missing files, size changes and (with check_hash) content changes are reported."""
    manifest = build_manifest(kaggle_cache)
    raw = tmp_path / "raw"
    assert len(find_problems(raw, manifest)) == 2
    (raw / "train" / "daily").mkdir(parents=True)
    (raw / "train" / "stations.csv").write_text("station_id\n9\n", encoding="utf-8")  # same size
    (raw / "train" / "daily" / "1.csv").write_text("x", encoding="utf-8")
    assert find_problems(raw, manifest) == ["size mismatch: train/daily/1.csv"]
    assert "hash mismatch: train/stations.csv" in find_problems(raw, manifest, check_hash=True)


def test_same_size_corruption_is_repaired_when_files_are_copied(
    tmp_path: Path, fake_kaggle: list[bool]
) -> None:
    """A file whose content changed but not its size is recopied during a download."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    download_data(raw, manifest_path)
    (raw / "train" / "daily" / "1.csv").write_text("a,b\n9,9\n", encoding="utf-8")  # same size
    (raw / "train" / "stations.csv").unlink()  # forces a non-skipped run
    report = download_data(raw, manifest_path)
    assert set(report.copied) == {"train/daily/1.csv", "train/stations.csv"}
    assert find_problems(raw, build_manifest(tmp_path / "cache"), check_hash=True) == []


def test_force_repairs_same_size_corruption(tmp_path: Path, fake_kaggle: list[bool]) -> None:
    """``force`` recopies everything, which also repairs a same-size corruption."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    download_data(raw, manifest_path)
    (raw / "train" / "daily" / "1.csv").write_text("a,b\n9,9\n", encoding="utf-8")
    download_data(raw, manifest_path, force=True)
    assert (raw / "train" / "daily" / "1.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_update_manifest_fetches_even_when_folder_is_complete(
    tmp_path: Path, kaggle_cache: Path, fake_kaggle: list[bool]
) -> None:
    """``update_manifest`` contacts Kaggle with force, adopts new files and drops removed ones."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    download_data(raw, manifest_path)
    (kaggle_cache / "train" / "daily" / "1.csv").unlink()
    (kaggle_cache / "train" / "daily" / "2.csv").write_text("a,b\n3,4\n", encoding="utf-8")
    report = download_data(raw, manifest_path, update_manifest=True)
    assert fake_kaggle == [False, True]
    assert report.copied == ("train/daily/2.csv",)
    assert not (raw / "train" / "daily" / "1.csv").exists()
    assert set(load_manifest(manifest_path)["files"]) == {
        "train/stations.csv",
        "train/daily/2.csv",
    }


def test_manifest_is_not_written_when_the_copy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_kaggle: list[bool]
) -> None:
    """If the final check fails, no manifest describing missing data is written."""
    raw, manifest_path = tmp_path / "raw", tmp_path / "manifest.json"
    monkeypatch.setattr(download, "find_problems", lambda *args, **kwargs: ["missing: x"])
    with pytest.raises(DataMismatchError):
        download_data(raw, manifest_path)
    assert not manifest_path.exists()


def test_unexpected_files_are_reported(tmp_path: Path, kaggle_cache: Path) -> None:
    """A data file absent from the manifest is reported by find_problems."""
    manifest = build_manifest(kaggle_cache)
    (kaggle_cache / "train" / "extra.csv").write_text("x", encoding="utf-8")
    assert find_problems(kaggle_cache, manifest) == ["unexpected: train/extra.csv"]


def test_missing_credentials_raise_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without token, .env or credential file, the download stops with setup instructions."""
    monkeypatch.chdir(tmp_path)  # No .env above this folder.
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(KaggleAccessError, match="KAGGLE_API_TOKEN"):
        download._fetch_from_kaggle(force=False)
