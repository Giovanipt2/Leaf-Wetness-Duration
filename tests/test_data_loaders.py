"""Tests of the guarded loaders and of the data bundle."""

from pathlib import Path

import pandas as pd
import pytest

from leafwet.data.constants import HOUR_START_COLUMN, TRAIN_SUBDIR
from leafwet.data.loaders import LeakageError, load_train_bundle
from tests.synthetic import write_station_folder

TRAIN_STATIONS = ["12232002", "33550003", "45234009"]
"""Real training-station identifiers used by the synthetic data."""

TEST_STATION = "84007004"
"""A real test station (Avignon)."""

YEARS = [2023, 2025]
"""Training years around the 2024 gap."""


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """Build a synthetic raw folder with three training stations.

    Args:
        tmp_path: Temporary folder provided by pytest.

    Returns:
        The raw folder (containing ``train/``).
    """
    write_station_folder(tmp_path / TRAIN_SUBDIR, TRAIN_STATIONS, YEARS)
    return tmp_path


def test_loads_every_station_and_year(raw_dir: Path) -> None:
    """Without filters, all stations and years are loaded with parsed types."""
    bundle = load_train_bundle(raw_dir)
    assert bundle.station_ids == TRAIN_STATIONS
    assert bundle.years == YEARS
    assert pd.api.types.is_datetime64_any_dtype(bundle.daily["date"])
    assert len(bundle.hourly) == 24 * len(bundle.daily)


def test_hour_24_belongs_to_the_same_day(raw_dir: Path) -> None:
    """``heure`` 24 starts at 23:00 of its own day, ``heure`` 1 at midnight."""
    hourly = load_train_bundle(raw_dir).hourly
    one_station = hourly[hourly["station_id"] == TRAIN_STATIONS[0]]
    first_day = one_station[one_station["date"] == one_station["date"].min()]
    starts = first_day.set_index("heure")[HOUR_START_COLUMN]
    assert starts.loc[1] == first_day["date"].iloc[0]
    assert starts.loc[24] == first_day["date"].iloc[0] + pd.Timedelta(hours=23)
    assert (hourly[HOUR_START_COLUMN].dt.normalize() == hourly["date"]).all()


def test_station_and_year_filters(raw_dir: Path) -> None:
    """Requested stations and years restrict every frame consistently."""
    bundle = load_train_bundle(raw_dir, stations=[TRAIN_STATIONS[0]], years=[2025])
    assert bundle.station_ids == [TRAIN_STATIONS[0]]
    assert bundle.years == [2025]
    assert set(bundle.hourly["station_id"]) == {TRAIN_STATIONS[0]}


def test_requesting_a_test_station_raises(raw_dir: Path) -> None:
    """Asking for a test station is refused before reading anything."""
    with pytest.raises(LeakageError, match="test stations"):
        load_train_bundle(raw_dir, stations=[TEST_STATION])


@pytest.mark.parametrize("year", [2024, 2026])
def test_requesting_a_test_year_raises(raw_dir: Path, year: int) -> None:
    """Asking for a test year is refused."""
    with pytest.raises(LeakageError, match="non-training years"):
        load_train_bundle(raw_dir, years=[year])


def test_test_station_in_the_folder_raises(tmp_path: Path) -> None:
    """A training folder that lists a test station is refused."""
    write_station_folder(tmp_path / TRAIN_SUBDIR, [*TRAIN_STATIONS, TEST_STATION], YEARS)
    with pytest.raises(LeakageError, match="test stations"):
        load_train_bundle(tmp_path)


def test_test_year_rows_in_the_files_raise(tmp_path: Path) -> None:
    """A folder containing test-year rows (e.g. the test folder) is refused."""
    write_station_folder(tmp_path / TRAIN_SUBDIR, TRAIN_STATIONS, [2024])
    with pytest.raises(LeakageError, match="non-training years"):
        load_train_bundle(tmp_path)


def test_unknown_station_raises(raw_dir: Path) -> None:
    """A station absent from stations.csv is a ValueError, not a silent empty bundle."""
    with pytest.raises(ValueError, match="unknown stations"):
        load_train_bundle(raw_dir, stations=["99999999"])


def test_bundle_filter_keeps_frames_consistent(raw_dir: Path) -> None:
    """Filtering a bundle applies the same stations to the three frames."""
    bundle = load_train_bundle(raw_dir).filter(stations=TRAIN_STATIONS[1:], years=[2023])
    for frame in (bundle.daily, bundle.hourly, bundle.stations):
        assert set(frame["station_id"]) == set(TRAIN_STATIONS[1:])
    assert bundle.years == [2023]


@pytest.mark.parametrize("selection", [{"stations": []}, {"years": []}])
def test_empty_selection_raises(raw_dir: Path, selection: dict[str, list[str]]) -> None:
    """Empty station or year lists are refused instead of returning an empty bundle."""
    with pytest.raises(ValueError, match="empty"):
        load_train_bundle(raw_dir, **selection)


def test_empty_date_raises_with_file_name(raw_dir: Path) -> None:
    """A blank ``date_j`` cell is reported with the file it comes from."""
    path = raw_dir / TRAIN_SUBDIR / "daily" / f"{TRAIN_STATIONS[0]}.csv"
    frame = pd.read_csv(path, dtype={"station_id": str})
    frame.loc[0, "date_j"] = None
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"{TRAIN_STATIONS[0]}.csv"):
        load_train_bundle(raw_dir)
