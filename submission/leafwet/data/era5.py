"""ERA5 reanalysis inputs at the station coordinates (external source, DEC-062).

The raw files come from the Open-Meteo archive API (``scripts/download_era5_openmeteo.py``): one
CSV per (station, period) in ``<external_dir>/era5_openmeteo/``, named
``<station_id>_<start>_<end>.csv``, with a metadata block, a blank line and an hourly table whose
timestamps are instants (GMT on the mainland, local time overseas — the clock of the station's
own hourly file).

:func:`attach_era5` adds the hourly ERA5 columns to ``bundle.hourly``: the instant ``T`` matches the
station row whose interval ends at ``T`` (``heure`` ``k`` covers ``((k−1) h, k h]`` and its
instantaneous ``t``/``u`` are read at ``k h``), i.e. ``hour_start = T − 1 h``. The merge is a left
join on the bundle's own rows, so ERA5 values can only reach station-hours the bundle already has:
a training bundle never receives anything from a test station or a test year, and missing files
or days simply leave NaN (the kit rule: the code must tolerate gaps).

The source is switched on by model parameters, never by the shared data options (whose hash
defines every completed run): ``params.features.era5`` for the daily feature builder
(:func:`era5_daily_features`) and ``params.era5`` for the sequence grids
(:data:`ERA5_CHANNELS` of :mod:`leafwet.data.sequences`). Nothing is learned here.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN, STATION_COLUMN
from leafwet.data.engineered import NIGHT_END_HOUR, NIGHT_MAX_RG, NIGHT_START_HOUR
from leafwet.utils.paths import resolve_repo_path

ERA5_SUBDIR = "era5_openmeteo"
"""Folder of the ERA5 files inside the external directory."""

ERA5_DIR = Path("data/external") / ERA5_SUBDIR
"""Default ERA5 folder of the research harness (relative to the repository root)."""

ERA5_DIR_ENV = "LEAFWET_ERA5_DIR"
"""Environment variable that overrides :data:`ERA5_DIR` (e.g. a frozen snapshot of the files)."""

CLEAR_SKY_MAX_CC = 25.0
"""Total cloud cover (%) below which an hour counts as clear (strong radiative cooling)."""

CALM_MAX_WS = 2.0
"""10 m wind (m/s) below which an hour counts as calm."""

LOW_CLOUD_MIN_CCL = 80.0
"""Low cloud cover (%) from which an hour counts as low cloud / fog."""

TIME_HEADER = "time"
"""First column of the hourly table of a raw file."""

SOURCE_COLUMNS = {
    "temperature_2m (°C)": "e5_t",
    "dew_point_2m (°C)": "e5_td",
    "cloud_cover (%)": "e5_cc",
    "cloud_cover_low (%)": "e5_ccl",
    "boundary_layer_height (m)": "e5_blh",
    "total_column_integrated_water_vapour (kg/m²)": "e5_tcwv",
    "wind_speed_10m (m/s)": "e5_ws",
    "soil_moisture_0_to_7cm (m³/m³)": "e5_sm",
}
"""Raw column → ERA5 input column."""

ERA5_COLUMNS = tuple(SOURCE_COLUMNS.values())
"""ERA5 input columns added to the hourly frame."""

INSTANT_TO_HOUR_START = pd.Timedelta(hours=1)
"""Offset from an instant to the start of the station hour ending at it."""


def read_era5_file(path: str | Path) -> pd.DataFrame:
    """Read the hourly table of one raw Open-Meteo CSV.

    Args:
        path: Raw file.

    Returns:
        ``hour_start`` and :data:`ERA5_COLUMNS` (absent variables are NaN).

    Raises:
        ValueError: If the file has no hourly table.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(f"{TIME_HEADER},")]
    if not starts:
        raise ValueError(f"{path}: no hourly table")
    frame = pd.read_csv(path, skiprows=starts[0])
    table = pd.DataFrame(
        {
            HOUR_START_COLUMN: pd.to_datetime(frame[TIME_HEADER]) - INSTANT_TO_HOUR_START,
        }
    )
    for source, column in SOURCE_COLUMNS.items():
        values = frame.get(source, np.nan)
        table[column] = pd.to_numeric(values, errors="coerce")
    return table


def read_era5(folder: str | Path, stations: list[str]) -> pd.DataFrame:
    """Read every ERA5 file of some stations.

    Args:
        folder: ERA5 folder (``<external_dir>/era5_openmeteo``); may be absent.
        stations: Stations to read (other stations' files are never opened).

    Returns:
        ``station_id``, ``hour_start`` and :data:`ERA5_COLUMNS`, one row per station-hour
        (empty when nothing is available).
    """
    folder = Path(folder)
    parts = []
    for station in sorted(set(stations)):
        for path in sorted(folder.glob(f"{station}_*.csv")) if folder.is_dir() else []:
            parts.append(read_era5_file(path).assign(**{STATION_COLUMN: station}))
    if not parts:
        return pd.DataFrame(columns=[STATION_COLUMN, HOUR_START_COLUMN, *ERA5_COLUMNS])
    table = pd.concat(parts, ignore_index=True)
    table = table.drop_duplicates([STATION_COLUMN, HOUR_START_COLUMN], keep="last")
    return table[[STATION_COLUMN, HOUR_START_COLUMN, *ERA5_COLUMNS]]


def attach_era5(bundle: DataBundle, folder: str | Path | None = None) -> DataBundle:
    """Add the ERA5 columns to the hourly rows of a bundle.

    Args:
        bundle: Bundle (training, validation or test inputs).
        folder: ERA5 folder; None uses ``$LEAFWET_ERA5_DIR`` if set, else :data:`ERA5_DIR`.

    Returns:
        The bundle whose ``hourly`` has :data:`ERA5_COLUMNS` (NaN where no ERA5 value exists);
        row order and every other column are unchanged.
    """
    if folder is None:
        folder = resolve_repo_path(os.environ.get(ERA5_DIR_ENV) or ERA5_DIR)
    hourly = bundle.hourly.drop(columns=[c for c in ERA5_COLUMNS if c in bundle.hourly])
    era5 = read_era5(folder, hourly[STATION_COLUMN].astype(str).unique().tolist())
    era5[STATION_COLUMN] = era5[STATION_COLUMN].astype(hourly[STATION_COLUMN].dtype)
    era5[HOUR_START_COLUMN] = pd.to_datetime(era5[HOUR_START_COLUMN]).astype(
        hourly[HOUR_START_COLUMN].dtype
    )
    merged = hourly.merge(era5, on=[STATION_COLUMN, HOUR_START_COLUMN], how="left", validate="m:1")
    merged.index = hourly.index
    return DataBundle(bundle.daily, merged, bundle.stations)


def ensure_era5(bundle: DataBundle) -> DataBundle:
    """Attach the ERA5 columns unless the bundle already carries them.

    Args:
        bundle: Bundle.

    Returns:
        A bundle whose hourly frame has :data:`ERA5_COLUMNS`.
    """
    if all(column in bundle.hourly for column in ERA5_COLUMNS):
        return bundle
    return attach_era5(bundle)


def era5_daily_features(bundle: DataBundle) -> pd.DataFrame:
    """Daily ERA5 aggregates of each civil day (night = ``rg`` ≤ 0, clock fallback).

    The night drives dew through radiative cooling (clear sky, calm air, shallow stable layer);
    low cloud and fog keep leaves wet; soil moisture feeds the night humidity.

    Args:
        bundle: Bundle (ERA5 columns are attached if missing).

    Returns:
        Features aligned with ``bundle.daily`` (fresh index): night and daily cloud cover, clear
        and clear-calm night hours, low-cloud hours, boundary-layer height (night mean of
        ``log1p``, daily minimum), water vapour, night wind, soil moisture and the reanalysis
        dew-point depression (night mean, daily minimum); NaN where no ERA5 value exists.
    """
    hourly = ensure_era5(bundle).hourly
    rg = hourly["rg"].to_numpy(dtype=float) if "rg" in hourly else np.full(len(hourly), np.nan)
    clock = hourly[HOUR_COLUMN].to_numpy()
    clock_night = (clock >= NIGHT_START_HOUR) | (clock <= NIGHT_END_HOUR)
    night = np.where(np.isnan(rg), clock_night, rg <= NIGHT_MAX_RG)
    cc, ccl = hourly["e5_cc"].to_numpy(dtype=float), hourly["e5_ccl"].to_numpy(dtype=float)
    ws = hourly["e5_ws"].to_numpy(dtype=float)
    dpd = hourly["e5_t"].to_numpy(dtype=float) - hourly["e5_td"].to_numpy(dtype=float)
    blh = np.log1p(np.clip(hourly["e5_blh"].to_numpy(dtype=float), 0, None))

    def night_only(values: np.ndarray) -> np.ndarray:
        return np.where(night, values, np.nan)

    def flag(condition: np.ndarray, *inputs: np.ndarray) -> np.ndarray:
        known = np.logical_and.reduce([~np.isnan(v) for v in inputs])
        return np.where(known, condition.astype(float), np.nan)

    frame = pd.DataFrame(
        {
            STATION_COLUMN: hourly[STATION_COLUMN].to_numpy(),
            DATE_COLUMN: hourly[DATE_COLUMN].to_numpy(),
            "e5_cc_night": night_only(cc),
            "e5_cc_mean": cc,
            "e5_ccl_night": night_only(ccl),
            "e5_ccl_day": np.where(night, np.nan, ccl),
            "e5_clear_night_hours": night_only(flag(cc < CLEAR_SKY_MAX_CC, cc)),
            "e5_clear_calm_hours": night_only(
                flag((cc < CLEAR_SKY_MAX_CC) & (ws < CALM_MAX_WS), cc, ws)
            ),
            "e5_low_cloud_hours": flag(ccl >= LOW_CLOUD_MIN_CCL, ccl),
            "e5_blh_night": night_only(blh),
            "e5_blh_min": blh,
            "e5_tcwv_mean": hourly["e5_tcwv"].to_numpy(dtype=float),
            "e5_ws_night": night_only(ws),
            "e5_sm_mean": hourly["e5_sm"].to_numpy(dtype=float),
            "e5_dpd_night": night_only(dpd),
            "e5_dpd_min": dpd,
        }
    )
    grouped = frame.groupby([STATION_COLUMN, DATE_COLUMN], sort=False)
    sums = ("e5_clear_night_hours", "e5_clear_calm_hours", "e5_low_cloud_hours")
    minima = ("e5_blh_min", "e5_dpd_min")
    means = [c for c in frame.columns[2:] if c not in sums and c not in minima]
    table = pd.concat(
        [
            grouped[means].mean(),
            grouped[list(minima)].min(),
            grouped[list(sums)].sum(min_count=1),
        ],
        axis=1,
    ).reset_index()
    keys = bundle.daily[[STATION_COLUMN, DATE_COLUMN]].reset_index(drop=True)
    merged = keys.merge(table, on=[STATION_COLUMN, DATE_COLUMN], how="left", validate="1:1")
    return merged.drop(columns=[STATION_COLUMN, DATE_COLUMN])
