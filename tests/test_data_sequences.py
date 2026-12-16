"""Tests of the hourly sequence data (family E, DEC-057): grid, windows, targets, normalisation."""

import numpy as np
import pandas as pd
import pytest

from leafwet.data.bundle import DataBundle
from leafwet.data.sequences import (
    MAX_LOOKAHEAD_HOURS,
    MAX_WINDOW_HOURS,
    VALUE_CHANNELS,
    build_sequence_data,
    fit_normaliser,
    normalised_inputs,
    window_indices,
)

STATIONS = pd.DataFrame(
    {"station_id": ["s1", "s2"], "latitude": [45.0, 46.0], "longitude": [2.0, 3.0],
     "altitude": [100, 200], "name": ["S1", "S2"]}
)  # fmt: skip
"""Two stations."""


def make_bundle(days: pd.DatetimeIndex) -> DataBundle:
    """Two stations whose hourly ``t`` encodes station, day and hour.

    Args:
        days: Days of both stations.

    Returns:
        The bundle.
    """
    daily, hourly = [], []
    for code, station in enumerate(["s1", "s2"]):
        daily.append(
            pd.DataFrame({"station_id": station, "date": days, "dh": np.arange(len(days)) + 1.0,
                          "tn": 5.0, "i1n": 3.0, "u9": 4.0, "um": 80.0, "rr": 0.0})
        )  # fmt: skip
        frame = pd.DataFrame(
            {"station_id": station, "date": np.repeat(days, 24),
             "heure": np.tile(np.arange(1, 25), len(days))}
        )  # fmt: skip
        frame["hour_start"] = frame["date"] + pd.to_timedelta(frame["heure"] - 1, unit="h")
        day_number = (frame["date"] - days[0]).dt.days
        frame["t"] = 1000 * code + 100 * day_number + frame["heure"]
        frame["u"], frame["rr"], frame["rg"], frame["vt"] = 80.0, 0.0, 10.0, 3.6
        frame["h"] = frame["heure"] / 24
        hourly.append(frame)
    return DataBundle(
        pd.concat(daily, ignore_index=True), pd.concat(hourly, ignore_index=True), STATIONS
    )


def test_windows_end_with_the_day_and_never_read_another_station() -> None:
    """The last 24 steps are the hours of D; earlier days of a station are its own or padding."""
    days = pd.date_range("2020-01-01", periods=4)
    bundle = make_bundle(days)
    data = build_sequence_data(bundle, context="basic")
    t = data.values[:, VALUE_CHANNELS.index("t")]
    windows = window_indices(data.day_end, 48)
    second_day_s2 = 5  # rows: s1 days 0..3, s2 days 0..3
    assert t[windows[second_day_s2, -24:]].tolist() == [1100.0 + h for h in range(1, 25)]
    assert t[windows[second_day_s2, -48:-24]].tolist() == [1000.0 + h for h in range(1, 25)]
    first_day_s2 = 4
    assert np.isnan(t[windows[first_day_s2, :48]]).all()  # padding, not station s1
    hourly_target = data.hourly_target[window_indices(data.day_end, 0)]
    assert np.allclose(hourly_target[0], np.arange(1, 25) / 24)
    assert data.daily_target.tolist() == [1, 2, 3, 4, 1, 2, 3, 4]


def test_gaps_are_missing_values_not_shifted_data() -> None:
    """A missing day leaves NaN in the window of the next day."""
    days = pd.DatetimeIndex(["2020-01-01", "2020-01-03"])
    data = build_sequence_data(make_bundle(days), context="basic")
    t = data.values[:, VALUE_CHANNELS.index("t")]
    window = window_indices(data.day_end, 24)[1]
    assert np.isnan(t[window[:24]]).all() and not np.isnan(t[window[24:]]).any()
    assert window_indices(data.day_end, MAX_WINDOW_HOURS).min() >= 0


def test_normaliser_is_learned_on_training_data_only() -> None:
    """Standardised training channels have mean 0; masks flag the missing values."""
    data = build_sequence_data(make_bundle(pd.date_range("2020-01-01", periods=3)), "basic")
    normaliser = fit_normaliser(data)
    grid, context = normalised_inputs(data, normaliser)
    known = ~np.isnan(data.values[:, 0])
    assert abs(grid[known, 0].mean()) < 1e-4
    n_values = len(VALUE_CHANNELS)
    assert (grid[~known, n_values] == 1).all() and (grid[known, n_values] == 0).all()
    assert np.isfinite(grid).all() and np.isfinite(context).all()


def test_context_is_aligned_on_training_names() -> None:
    """Test-time context follows the training column order; unknown columns are NaN."""
    bundle = make_bundle(pd.date_range("2020-01-01", periods=2))
    names = ("u9", "latitude", "not_a_column")
    data = build_sequence_data(bundle, "basic", context_names=names)
    assert data.context_names == names and np.isnan(data.context[:, 2]).all()


def test_lookahead_reads_the_next_day_inputs_and_never_another_station() -> None:
    """The look-ahead steps are the first hours of D+1 of the same station, NaN after its last day.

    Station s1's last day is followed in the concatenated grids by station s2: its look-ahead
    must be padding, not s2's first hours.
    """
    days = pd.date_range("2020-01-01", periods=3)
    data = build_sequence_data(make_bundle(days), context="basic")
    t = data.values[:, VALUE_CHANNELS.index("t")]
    windows = window_indices(data.day_end, 24, lookahead_hours=6)
    assert windows.shape == (6, 24 + 24 + 6)
    first_day_s1 = 0
    assert t[windows[first_day_s1, 24:48]].tolist() == [float(h) for h in range(1, 25)]
    assert t[windows[first_day_s1, 48:]].tolist() == [100.0 + h for h in range(1, 7)]
    last_day_s1 = 2
    assert np.isnan(t[windows[last_day_s1, 48:]]).all()  # padding, not station s2
    assert window_indices(data.day_end, MAX_WINDOW_HOURS, MAX_LOOKAHEAD_HOURS).max() < len(t)


def test_lookahead_is_bounded() -> None:
    """A look-ahead longer than the grid padding is refused."""
    with pytest.raises(ValueError, match="lookahead"):
        window_indices(np.array([100]), 24, MAX_LOOKAHEAD_HOURS + 1)
