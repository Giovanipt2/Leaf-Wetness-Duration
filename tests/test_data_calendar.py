"""Tests of the calendar-safe lag (DEC-012)."""

import pandas as pd
import pytest

from leafwet.data.calendar import lag_by_date


def daily(dates: list[str], values: list[float], station: str = "s1") -> pd.DataFrame:
    """Build a small daily frame.

    Args:
        dates: Days as ``YYYY-MM-DD``.
        values: Values of column ``rr``.
        station: Station identifier.

    Returns:
        Frame with ``station_id``, ``date`` and ``rr``.
    """
    return pd.DataFrame({"station_id": station, "date": pd.to_datetime(dates), "rr": values})


def test_lag_uses_the_previous_calendar_day() -> None:
    """Consecutive days get the previous value; the first day is NaN."""
    lagged = lag_by_date(daily(["2023-05-01", "2023-05-02"], [1.0, 2.0]), ["rr"])
    assert pd.isna(lagged["rr_lag1"].iloc[0])
    assert lagged["rr_lag1"].iloc[1] == 1.0


def test_lag_never_crosses_the_missing_test_year() -> None:
    """2025-01-01 does not look back at 2023-12-31 when 2024 is absent."""
    frame = daily(["2023-12-31", "2025-01-01"], [5.0, 0.0])
    assert lag_by_date(frame, ["rr"])["rr_lag1"].isna().all()


def test_lag_between_test_years_is_nan() -> None:
    """2026-01-01 does not look back at 2024-12-31 in the test inputs."""
    frame = daily(["2024-12-31", "2026-01-01"], [5.0, 0.0])
    assert lag_by_date(frame, ["rr"])["rr_lag1"].isna().all()


def test_lag_stays_within_each_station() -> None:
    """A station never receives another station's values."""
    frame = pd.concat(
        [daily(["2023-05-01"], [9.0], "a"), daily(["2023-05-02"], [1.0], "b")], ignore_index=True
    )
    assert lag_by_date(frame, ["rr"])["rr_lag1"].isna().all()


def test_lag_is_aligned_with_the_input_index() -> None:
    """The output keeps the input index, whatever the row order."""
    frame = daily(["2023-05-02", "2023-05-01"], [2.0, 1.0]).set_index(pd.Index([10, 20]))
    lagged = lag_by_date(frame, ["rr"], days=1)
    assert list(lagged.index) == [10, 20]
    assert lagged.loc[10, "rr_lag1"] == 1.0


def test_invalid_inputs_raise() -> None:
    """Non-positive lags and duplicate station-days are refused."""
    frame = daily(["2023-05-01", "2023-05-01"], [1.0, 2.0])
    with pytest.raises(ValueError):
        lag_by_date(frame.iloc[:1], ["rr"], days=0)
    with pytest.raises(ValueError):
        lag_by_date(frame, ["rr"])
