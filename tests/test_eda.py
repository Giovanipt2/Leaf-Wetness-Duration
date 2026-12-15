"""Tests of the EDA computations that drive decisions (alignment, flags, spells, redundancy)."""

import numpy as np
import pandas as pd

from leafwet import eda
from leafwet.data.bundle import DataBundle


def bundle_with(daily: pd.DataFrame, hourly: pd.DataFrame) -> DataBundle:
    """Wrap frames into a bundle with one station.

    Args:
        daily: Daily frame.
        hourly: Hourly frame.

    Returns:
        The bundle.
    """
    stations = pd.DataFrame({"station_id": ["s1"], "latitude": [45.0], "longitude": [2.0],
                             "altitude": [100], "name": ["S1"]})  # fmt: skip
    return DataBundle(daily, hourly, stations)


def hourly_for(days: pd.DatetimeIndex, wetness: np.ndarray) -> pd.DataFrame:
    """Hourly frame of one station with a given ``h`` series.

    Args:
        days: Consecutive days.
        wetness: One ``h`` value per hour.

    Returns:
        Hourly frame.
    """
    hours = np.tile(np.arange(1, 25), len(days))
    dates = np.repeat(days, 24)
    frame = pd.DataFrame({"station_id": "s1", "date": dates, "heure": hours, "h": wetness})
    frame["hour_start"] = frame["date"] + pd.to_timedelta(frame["heure"] - 1, unit="h")
    frame["rr"] = 0.0
    return frame


def test_day_alignment_finds_the_right_window() -> None:
    """When dh is the sum of h of the same day, shift 0 has zero error."""
    days = pd.date_range("2023-01-01", periods=5)
    wetness = np.random.default_rng(0).uniform(0, 1, 24 * len(days))
    hourly = hourly_for(days, wetness)
    dh = hourly.groupby("date")["h"].sum().to_numpy()
    daily = pd.DataFrame({"station_id": "s1", "date": days, "dh": dh})
    table = eda.day_alignment(bundle_with(daily, hourly), "h", "dh", shifts=(-1, 0, 1))
    assert table["mae"].idxmin() == 0 and table.loc[0, "mae"] < 1e-9


def test_sensor_flags() -> None:
    """Constant non-zero runs and rainy dry days are flagged; zero runs only when long."""
    days = pd.date_range("2023-01-01", periods=10)
    daily = pd.DataFrame(
        {
            "station_id": "s1",
            "date": days,
            "dh": [5.0] * 8 + [0.0, 0.0],
            "rr": [0.0] * 9 + [10.0],
            "un": [80.0] * 10,
        }
    )
    hourly = hourly_for(days, np.zeros(24 * len(days)))
    flags = eda.sensor_flags(bundle_with(daily, hourly)).set_index("date")
    assert flags["constant_run"].iloc[:8].all() and not flags["constant_run"].iloc[8:].any()
    assert not flags["long_zero_run"].any()
    assert flags.loc[days[-1], "dry_rainy_day"]


def test_wet_spells_cross_midnight() -> None:
    """A spell from 22:00 to 02:00 is one 4-hour spell crossing midnight."""
    days = pd.date_range("2023-01-01", periods=2)
    wetness = np.zeros(48)
    wetness[22:26] = 1.0
    spells = eda.wet_spells(hourly_for(days, wetness))
    assert len(spells) == 1
    assert spells.loc[0, "length_h"] == 4 and spells.loc[0, "crosses_midnight"]


def test_redundancy_clusters_group_monotone_copies() -> None:
    """Monotone transforms of the same variable are clustered; independent noise is not."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    features = pd.DataFrame({"a": x, "b": np.exp(x), "c": rng.normal(size=500)})
    assert eda.redundancy_clusters(features) == [["a", "b"]]


def test_binned_medians_are_monotone_for_a_monotone_relation() -> None:
    """The target median rises with the feature when y = 2x."""
    x = pd.Series(np.linspace(0, 1, 1000))
    table = eda.binned_medians(x, 2 * x, n_bins=10)
    assert len(table) == 10 and table["median"].is_monotonic_increasing
