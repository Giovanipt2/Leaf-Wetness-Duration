"""Tests of the ERA5 external source (DEC-062): parsing, clock alignment, isolation, features."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leafwet.data.build import FeatureOptions, build_features
from leafwet.data.bundle import DataBundle
from leafwet.data.era5 import (
    ERA5_COLUMNS,
    SOURCE_COLUMNS,
    attach_era5,
    era5_daily_features,
    read_era5_file,
)
from leafwet.data.sequences import ERA5_CHANNELS, VALUE_CHANNELS, build_sequence_data

DAYS = pd.date_range("2019-01-01", periods=2, freq="D")
"""Days of the synthetic stations."""

STATIONS = pd.DataFrame(
    {"station_id": ["s1", "s2"], "latitude": [45.0, 46.0], "longitude": [2.0, 3.0],
     "altitude": [100, 200], "name": ["S1", "S2"]}
)  # fmt: skip
"""Two stations: s1 has an ERA5 file, s2 has none."""


def write_raw_file(folder: Path, name: str, instants: pd.DatetimeIndex, cloud: np.ndarray) -> Path:
    """Write a file laid out like an Open-Meteo CSV (metadata, blank line, hourly table).

    Args:
        folder: Destination folder.
        name: File name.
        instants: Hourly instants.
        cloud: Total cloud cover of each instant (the other variables are constants).

    Returns:
        The file path.
    """
    header = ",".join(["time", *SOURCE_COLUMNS])
    constants = ["90", "300", "15", "1.5", "0.3"]
    rows = [
        ",".join([f"{t:%Y-%m-%dT%H:%M}", "10.0", "9.0", f"{c:.0f}", *constants])
        for t, c in zip(instants, cloud, strict=True)
    ]
    text = "latitude,longitude,elevation\n45.0,2.0,100\n\n" + "\n".join([header, *rows]) + "\n"
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def make_bundle() -> DataBundle:
    """Two stations, two days, every hour (``rg`` = 0 at night hours 21–6, 50 otherwise).

    Returns:
        The bundle.
    """
    daily, hourly = [], []
    for station in ["s1", "s2"]:
        daily.append(pd.DataFrame({"station_id": station, "date": DAYS, "dh": 5.0, "u9": 4.0}))
        for day in DAYS:
            heure = np.arange(1, 25)
            hourly.append(
                pd.DataFrame(
                    {
                        "station_id": station,
                        "date": day,
                        "heure": heure,
                        "hour_start": day + pd.to_timedelta(heure - 1, unit="h"),
                        "t": 5.0,
                        "u": 90.0,
                        "rg": np.where((heure >= 21) | (heure <= 6), 0.0, 50.0),
                        "h": 0.0,
                    }
                )
            )
    return DataBundle(
        pd.concat(daily, ignore_index=True), pd.concat(hourly, ignore_index=True), STATIONS
    )


@pytest.fixture
def era5_folder(tmp_path: Path) -> Path:
    """Folder with an ERA5 file of s1 (cloud = hour of the instant) and a broken file of s9."""
    instants = pd.date_range("2019-01-01 00:00", "2019-01-03 00:00", freq="h")
    write_raw_file(tmp_path, "s1_20190101_20190102.csv", instants, instants.hour.to_numpy())
    (tmp_path / "s9_20190101_20190102.csv").write_text("not a table\n", encoding="utf-8")
    return tmp_path


def test_read_era5_file_maps_instants_to_hour_starts(era5_folder: Path) -> None:
    """The instant T becomes the start of the station hour ending at T (T − 1 h)."""
    table = read_era5_file(era5_folder / "s1_20190101_20190102.csv")
    assert list(table.columns) == ["hour_start", *ERA5_COLUMNS]
    first = table.iloc[1]
    assert first["hour_start"] == pd.Timestamp("2019-01-01 00:00")
    assert first["e5_cc"] == 1.0


def test_attach_era5_aligns_clock_and_keeps_rows(era5_folder: Path) -> None:
    """Hour k of day D gets the instant D + k h; s2 (no file) stays NaN; rows are unchanged."""
    bundle = make_bundle()
    attached = attach_era5(bundle, era5_folder)
    hourly = attached.hourly
    assert len(hourly) == len(bundle.hourly)
    assert hourly.index.equals(bundle.hourly.index)
    s1 = hourly[hourly["station_id"] == "s1"]
    # heure 1 of 2019-01-01 → instant 01:00; heure 24 → instant 00:00 of the next day.
    assert s1.loc[s1["heure"] == 1, "e5_cc"].iloc[0] == 1.0
    assert s1.loc[s1["heure"] == 24, "e5_cc"].iloc[0] == 0.0
    assert hourly.loc[hourly["station_id"] == "s2", list(ERA5_COLUMNS)].isna().all().all()


def test_attach_era5_never_reads_other_stations(era5_folder: Path) -> None:
    """The broken file of s9 would raise if opened: only the bundle's stations are read."""
    attach_era5(make_bundle(), era5_folder)


def test_attach_era5_tolerates_a_missing_folder(tmp_path: Path) -> None:
    """Without any file, every ERA5 column exists and is NaN."""
    attached = attach_era5(make_bundle(), tmp_path / "absent")
    assert attached.hourly[list(ERA5_COLUMNS)].isna().all().all()


def test_era5_daily_features_count_clear_night_hours(era5_folder: Path) -> None:
    """Clear night hours = night hours with cloud < 25 %; NaN for a station without data."""
    bundle = attach_era5(make_bundle(), era5_folder)
    features = era5_daily_features(bundle)
    assert len(features) == len(bundle.daily)
    # Day 1 of s1, night hours (heure 21–24 and 1–6) carry cloud = instant hour 21–23, 0, 1–6:
    # every one of them is below 25 %, so 10 clear hours.
    assert features.loc[0, "e5_clear_night_hours"] == 10
    assert features.loc[0, "e5_cc_night"] == pytest.approx(np.mean([*range(1, 7), 21, 22, 23, 0]))
    assert features.iloc[2:].isna().all().all()


def test_build_features_era5_switch(era5_folder: Path) -> None:
    """The ERA5 aggregates appear only with ``era5``."""
    bundle = attach_era5(make_bundle(), era5_folder)
    options = {"physics": False, "lag_days": 0, "smoothing": False}
    without = build_features(bundle, FeatureOptions(**options))
    with_era5 = build_features(bundle, FeatureOptions(**options, era5=True))
    assert not any(column.startswith("e5_") for column in without.columns)
    assert "e5_cc_night" in with_era5.columns
    assert len(with_era5) == len(bundle.daily)


def test_sequence_grid_has_era5_channels(era5_folder: Path) -> None:
    """With ``era5`` the grid gains the ERA5 channels after the station channels."""
    bundle = attach_era5(make_bundle(), era5_folder)
    plain = build_sequence_data(bundle, context="basic")
    data = build_sequence_data(bundle, context="basic", era5=True)
    assert plain.values.shape[1] == len(VALUE_CHANNELS)
    assert data.values.shape[1] == len(VALUE_CHANNELS) + len(ERA5_CHANNELS)
    cloud = data.values[:, len(VALUE_CHANNELS) + ERA5_CHANNELS.index("e5_cc")]
    assert np.nanmax(cloud) == 23.0
