"""Loaders of the competition CSV files, with leakage guards.

:func:`load_train_bundle` is the only way to obtain training data in the harness. It refuses, by
raising :class:`LeakageError`:

* any request for a test station or a year outside :data:`~leafwet.data.constants.TRAIN_YEARS`;
* any loaded row that belongs to a test station or to a forbidden year (e.g. if ``raw_dir``
  pointed to the test folder by mistake).

Parsing rules (D-loader): ``station_id`` is a string; ``date_j`` becomes ``date``
(``datetime64``); in hourly files ``heure`` 1..24 covers the *previous* hour of the same day, so
``heure`` 24 belongs to day ``date`` (23:00–24:00) and ``hour_start = date + (heure - 1) h``.
"""

import os
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_SUBDIR,
    DATE_COLUMN,
    DEFAULT_RAW_DIR,
    HOUR_COLUMN,
    HOUR_START_COLUMN,
    HOURLY_SUBDIR,
    RAW_DATE_COLUMN,
    STATION_COLUMN,
    STATIONS_FILE,
    TEST_STATION_IDS,
    TRAIN_SUBDIR,
    TRAIN_YEARS,
)
from leafwet.utils.log import get_logger
from leafwet.utils.paths import resolve_repo_path

logger = get_logger(__name__)

FIRST_HOUR = 1
"""Smallest valid value of ``heure``."""

LAST_HOUR = 24
"""Largest valid value of ``heure``."""


class LeakageError(RuntimeError):
    """Raised when data from a test station or a forbidden year would enter training."""


def _check_stations_allowed(station_ids: Iterable[str], context: str) -> None:
    """Refuse any test station.

    Args:
        station_ids: Station identifiers to check.
        context: Description of where the stations come from, for the error message.

    Raises:
        LeakageError: If a test station is present.
    """
    forbidden = sorted(set(station_ids) & TEST_STATION_IDS)
    if forbidden:
        raise LeakageError(f"{context} contains test stations {forbidden}")


def _check_years_allowed(years: Iterable[int], context: str) -> None:
    """Refuse any year outside the training years.

    Args:
        years: Years to check.
        context: Description of where the years come from, for the error message.

    Raises:
        LeakageError: If a year is not a training year.
    """
    forbidden = sorted({int(year) for year in years} - TRAIN_YEARS)
    if forbidden:
        raise LeakageError(f"{context} contains non-training years {forbidden}")


def check_training_frame(frame: pd.DataFrame, context: str) -> None:
    """Assert that every row of a loaded frame may be used for training.

    Args:
        frame: Frame with ``station_id`` and ``date`` columns.
        context: Description of the frame, for the error message.

    Raises:
        LeakageError: If a row belongs to a test station or a non-training year.
    """
    _check_stations_allowed(frame[STATION_COLUMN].unique(), context)
    _check_years_allowed(frame[DATE_COLUMN].dt.year.unique(), context)


def read_stations(folder: str | os.PathLike[str]) -> pd.DataFrame:
    """Read ``stations.csv`` of a data folder.

    Args:
        folder: Folder containing ``stations.csv`` (e.g. ``data/raw/train``).

    Returns:
        One row per station, ``station_id`` as string.
    """
    return pd.read_csv(Path(folder) / STATIONS_FILE, dtype={STATION_COLUMN: str})


def read_daily_file(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read one daily CSV file.

    Args:
        path: Path of ``daily/<station_id>.csv``.

    Returns:
        The rows with ``station_id`` as string and ``date_j`` parsed into ``date``.

    Raises:
        ValueError: If a ``date_j`` value is empty.
    """
    frame = pd.read_csv(path, dtype={STATION_COLUMN: str})
    frame[RAW_DATE_COLUMN] = pd.to_datetime(frame[RAW_DATE_COLUMN], format="%Y-%m-%d")
    empty_dates = frame[RAW_DATE_COLUMN].isna()
    if empty_dates.any():
        rows = list(frame.index[empty_dates][:3])
        raise ValueError(f"{path}: empty '{RAW_DATE_COLUMN}' in rows {rows}")
    return frame.rename(columns={RAW_DATE_COLUMN: DATE_COLUMN})


def read_hourly_file(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read one hourly CSV file and add the start time of each hour.

    Args:
        path: Path of ``hourly/<station_id>.csv``.

    Returns:
        The rows with ``station_id`` as string, ``date`` parsed and ``hour_start`` added right
        after ``heure``.

    Raises:
        ValueError: If ``heure`` has values outside 1..24.
    """
    frame = read_daily_file(path)
    hours = frame[HOUR_COLUMN]
    if not hours.between(FIRST_HOUR, LAST_HOUR).all():
        raise ValueError(f"{path}: '{HOUR_COLUMN}' must be in {FIRST_HOUR}..{LAST_HOUR}")
    hour_start = frame[DATE_COLUMN] + pd.to_timedelta(hours - FIRST_HOUR, unit="h")
    frame.insert(frame.columns.get_loc(HOUR_COLUMN) + 1, HOUR_START_COLUMN, hour_start)
    return frame


def _read_station_files(folder: Path, station_ids: list[str], hourly: bool) -> pd.DataFrame:
    """Read and concatenate the daily or hourly files of several stations.

    Args:
        folder: Data folder (containing ``daily/`` and ``hourly/``).
        station_ids: Stations to read.
        hourly: Read hourly files if True, daily files otherwise.

    Returns:
        The concatenated rows, sorted by station and time.
    """
    subdir = HOURLY_SUBDIR if hourly else DAILY_SUBDIR
    reader = read_hourly_file if hourly else read_daily_file
    frames = [reader(folder / subdir / f"{station}.csv") for station in station_ids]
    order = [STATION_COLUMN, DATE_COLUMN] + ([HOUR_COLUMN] if hourly else [])
    return pd.concat(frames, ignore_index=True).sort_values(order, ignore_index=True)


def load_train_bundle(
    raw_dir: str | os.PathLike[str] = DEFAULT_RAW_DIR,
    stations: Iterable[str] | None = None,
    years: Iterable[int] | None = None,
) -> DataBundle:
    """Load training data through the leakage guards.

    Args:
        raw_dir: Folder with the competition files (containing ``train/``); a relative path is
            anchored at the repository root.
        stations: Stations to load; None loads every station of ``train/stations.csv``.
        years: Years to keep; None keeps every training year.

    Returns:
        The guarded bundle.

    Raises:
        LeakageError: If a test station or a non-training year is requested or found in the
            files.
        FileNotFoundError: If a station file is missing.
        ValueError: If ``stations`` or ``years`` is empty, or a station is unknown.
    """
    folder = resolve_repo_path(raw_dir) / TRAIN_SUBDIR
    if years is not None:
        years = sorted({int(year) for year in years})
        if not years:
            raise ValueError("years is empty: pass None to load every training year")
        _check_years_allowed(years, "requested years")
    station_table = read_stations(folder)
    _check_stations_allowed(station_table[STATION_COLUMN], f"{folder / STATIONS_FILE}")
    if stations is None:
        station_ids = sorted(station_table[STATION_COLUMN])
    else:
        station_ids = sorted({str(station) for station in stations})
        if not station_ids:
            raise ValueError("stations is empty: pass None to load every training station")
        _check_stations_allowed(station_ids, "requested stations")
        unknown = sorted(set(station_ids) - set(station_table[STATION_COLUMN]))
        if unknown:
            raise ValueError(f"unknown stations {unknown} (not in {folder / STATIONS_FILE})")

    daily = _read_station_files(folder, station_ids, hourly=False)
    hourly = _read_station_files(folder, station_ids, hourly=True)
    check_training_frame(daily, f"{folder / DAILY_SUBDIR}")
    check_training_frame(hourly, f"{folder / HOURLY_SUBDIR}")

    bundle = DataBundle(
        daily=daily,
        hourly=hourly,
        stations=station_table[station_table[STATION_COLUMN].isin(station_ids)].reset_index(
            drop=True
        ),
    )
    if years is not None:
        bundle = bundle.filter(years=years)
    logger.info(
        "loaded %d stations, %d daily rows, %d hourly rows",
        len(station_ids),
        len(bundle.daily),
        len(bundle.hourly),
    )
    return bundle
