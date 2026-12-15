"""Synthetic competition data in the distributed format, for tests (no real data needed)."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from leafwet.data.constants import (
    DAILY_SUBDIR,
    HOURLY_SUBDIR,
    RAW_DATE_COLUMN,
    STATION_COLUMN,
    STATIONS_FILE,
)

HOURS_PER_DAY = 24
"""Number of hourly rows per day."""

SYNTHETIC_SEED = 0
"""Seed of the random values."""


def write_station_folder(
    folder: Path,
    station_ids: Iterable[str],
    years: Iterable[int],
    days_per_year: int = 3,
) -> Path:
    """Write ``stations.csv``, ``daily/`` and ``hourly/`` for some stations and years.

    Each year contributes its first ``days_per_year`` days, plus 31 December so that year
    boundaries can be tested.

    Args:
        folder: Folder to create (e.g. ``<tmp>/raw/train``).
        station_ids: Stations to write.
        years: Years to cover.
        days_per_year: Number of days written at the start of each year.

    Returns:
        The folder.
    """
    rng = np.random.default_rng(SYNTHETIC_SEED)
    stations = sorted(station_ids)
    dates = sorted(
        {
            day
            for year in years
            for day in [
                *pd.date_range(f"{year}-01-01", periods=days_per_year),
                pd.Timestamp(f"{year}-12-31"),
            ]
        }
    )
    (folder / DAILY_SUBDIR).mkdir(parents=True, exist_ok=True)
    (folder / HOURLY_SUBDIR).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            STATION_COLUMN: stations,
            "name": [f"STATION {station}" for station in stations],
            "altitude": rng.integers(0, 1000, len(stations)),
            "longitude": rng.uniform(-4, 8, len(stations)),
            "latitude": rng.uniform(42, 51, len(stations)),
        }
    ).to_csv(folder / STATIONS_FILE, index=False)
    day_strings = [day.strftime("%Y-%m-%d") for day in dates]
    for station in stations:
        n_hours = len(dates) * HOURS_PER_DAY
        wetness = rng.uniform(0, 1, n_hours).round(2)
        pd.DataFrame(
            {
                STATION_COLUMN: station,
                RAW_DATE_COLUMN: day_strings,
                "dh": wetness.reshape(len(dates), HOURS_PER_DAY).sum(axis=1).round(2),
                "tm": rng.normal(12, 6, len(dates)).round(1),
                "tn": rng.normal(7, 5, len(dates)).round(1),
                "i1n": rng.normal(5, 5, len(dates)).round(1),
                "um": rng.uniform(40, 100, len(dates)).round(0),
                "un": rng.uniform(20, 90, len(dates)).round(0),
                "u9": rng.uniform(0, 24, len(dates)).round(1),
                "rr": rng.exponential(2, len(dates)).round(1),
            }
        ).to_csv(folder / DAILY_SUBDIR / f"{station}.csv", index=False)
        pd.DataFrame(
            {
                STATION_COLUMN: station,
                RAW_DATE_COLUMN: np.repeat(day_strings, HOURS_PER_DAY),
                "heure": np.tile(np.arange(1, HOURS_PER_DAY + 1), len(dates)),
                "h": wetness,
                "t": rng.normal(12, 6, n_hours).round(1),
                "u": rng.uniform(30, 100, n_hours).round(0),
                "rr": np.where(rng.uniform(size=n_hours) < 0.1, 0.4, 0.0),
                "rg": np.tile(np.r_[np.zeros(6), np.full(14, 50.0), np.zeros(4)], len(dates)),
                "vt": rng.uniform(0, 15, n_hours).round(0),
            }
        ).to_csv(folder / HOURLY_SUBDIR / f"{station}.csv", index=False)
    return folder
