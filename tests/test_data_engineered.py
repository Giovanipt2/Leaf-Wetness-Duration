"""Tests of the candidate physics-informed features."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.engineered import (
    DAILY_FEATURES,
    HOURLY_FEATURES,
    day_length,
    dew_point,
    engineered_features,
    hourly_to_daily,
    smoothed_previous_days,
    vapour_pressure_deficit,
)
from leafwet.data.loaders import load_train_bundle
from tests.synthetic import write_station_folder


def test_dew_point_reference_values() -> None:
    """Saturated air: Td = T; 20 °C at 50 % RH: Td ≈ 9.3 °C."""
    assert dew_point(np.array([20.0]), np.array([100.0]))[0] == pytest.approx(20.0)
    assert dew_point(np.array([20.0]), np.array([50.0]))[0] == pytest.approx(9.26, abs=0.05)


def test_vpd_reference_values() -> None:
    """Saturated air has no deficit; 20 °C at 50 % RH ≈ 1.17 kPa."""
    assert vapour_pressure_deficit(np.array([20.0]), np.array([100.0]))[0] == 0.0
    assert vapour_pressure_deficit(np.array([20.0]), np.array([50.0]))[0] == pytest.approx(
        1.169, abs=0.01
    )


def test_day_length_reference_values() -> None:
    """12 h at the equator; long June and short December days at 48° N."""
    assert day_length(np.array([0.0]), np.array([100]))[0] == pytest.approx(12.0, abs=0.1)
    assert day_length(np.array([48.0]), np.array([172]))[0] == pytest.approx(16.0, abs=0.3)
    assert day_length(np.array([48.0]), np.array([355]))[0] == pytest.approx(8.3, abs=0.3)


def hourly_frame(rows: list[tuple[str, int, float, float, float, float, float]]) -> pd.DataFrame:
    """Build an hourly frame from (date, heure, t, u, rr, rg, vt) rows of one station.

    Args:
        rows: Hourly values.

    Returns:
        Hourly frame with ``station_id``, ``date``, ``heure`` and ``hour_start``.
    """
    frame = pd.DataFrame(rows, columns=["date", "heure", "t", "u", "rr", "rg", "vt"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame["hour_start"] = frame["date"] + pd.to_timedelta(frame["heure"] - 1, unit="h")
    frame.insert(0, "station_id", "s1")
    return frame


def test_hourly_aggregation_counts_and_runs() -> None:
    """Humid hours, longest run, night, rain and hours since rain on a hand-made day."""
    humidity = [95, 95, 95, 50, 95, 95] + [60] * 18
    rows = [
        ("2023-05-01", hour, 10.0, humidity[hour - 1], 1.0 if hour == 2 else 0.0,
         0.0 if hour <= 6 else 30.0, 2.0)
        for hour in range(1, 25)
    ]  # fmt: skip
    daily = hourly_to_daily(hourly_frame(rows)).iloc[0]
    assert daily["n_hours"] == 24
    assert daily["night_hours"] == 6
    assert daily["rh90_hours_night"] == 5 and daily["rh90_hours_day"] == 0
    assert daily["rh90_longest_run"] == 3
    assert daily["rain_hours"] == 1
    assert daily["hours_since_rain"] == 22  # rain at heure 2, day ends at heure 24
    assert daily["calm_night_hours"] == 6  # 2 km/h < 1.5 m/s


def test_hours_since_rain_does_not_cross_gaps() -> None:
    """After a missing day the count restarts (NaN until the next rain, DEC-012)."""
    day1 = [("2023-05-01", h, 10.0, 80.0, 1.0 if h == 1 else 0.0, 0.0, 5.0) for h in range(1, 25)]
    day3 = [("2023-05-03", h, 10.0, 80.0, 0.0, 0.0, 5.0) for h in range(1, 25)]
    daily = hourly_to_daily(hourly_frame(day1 + day3))
    assert daily.loc[0, "hours_since_rain"] == 23
    assert np.isnan(daily.loc[1, "hours_since_rain"])


def test_smoothing_uses_previous_days_and_restarts_after_gaps() -> None:
    """s(d−1) with α = 0.5; a missing day restarts the smoothing."""
    daily = pd.DataFrame(
        {
            "station_id": "s1",
            "date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-05"]),
            "rr": [4.0, 0.0, 2.0, 8.0],
        }
    )
    smoothed = smoothed_previous_days(daily, ("rr",), alpha=0.5)["rr_ewm_prev"].tolist()
    assert np.isnan(smoothed[0]) and smoothed[1] == 4.0 and smoothed[2] == 2.0
    assert np.isnan(smoothed[3])
    with pytest.raises(ValueError):
        smoothed_previous_days(daily, ("rr",), alpha=0.0)


def test_engineered_features_align_with_daily_rows(tmp_path: Path) -> None:
    """One row per daily row, every candidate feature present, no target used."""
    write_station_folder(tmp_path / TRAIN_SUBDIR, ["12232002", "33550003"], [2022, 2023])
    bundle = load_train_bundle(tmp_path)
    features = engineered_features(bundle)
    assert len(features) == len(bundle.daily)
    assert set(HOURLY_FEATURES) | set(DAILY_FEATURES) <= set(features.columns)
    assert not {"dh", "h"} & set(features.columns)
    assert features["n_hours"].eq(24).all()
