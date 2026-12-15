"""Tests of the last-resort fallback prediction (D-coverage, DEC-033)."""

import numpy as np
import pandas as pd
import pytest

from leafwet.data.climate import TEST_CLIMATE_GROUPS, TEST_STATION_GROUPS, prediction_groups
from leafwet.data.constants import TEST_STATION_IDS
from leafwet.models.fallback import MonthClimateMedian
from leafwet.models.registry import available_models


def daily(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Daily frame from ``(station_id, date, dh)`` tuples.

    Args:
        rows: Rows.

    Returns:
        The frame.
    """
    frame = pd.DataFrame(rows, columns=["station_id", "date", "dh"])
    return frame.assign(date=pd.to_datetime(frame["date"]))


def test_fallback_uses_month_type_then_month_then_overall() -> None:
    """Known month × type → its median; unknown type → month median; unknown month → overall."""
    train = daily(
        [("a", "2020-01-01", 2.0), ("a", "2020-01-02", 4.0), ("b", "2020-01-01", 10.0),
         ("b", "2020-02-01", 6.0), ("a", "2020-02-01", np.nan)]
    )  # fmt: skip
    fallback = MonthClimateMedian({"a": "8", "b": "5", "t": "8"}).fit(train)
    test = daily([("t", "2024-01-05", np.nan), ("x", "2024-01-05", np.nan), ("t", "2024-03-01", 0)])
    assert fallback.predict(test).tolist() == [3.0, 4.0, 5.0]


def test_fill_only_replaces_missing_predictions() -> None:
    """Known predictions are kept; NaN ones get the fallback."""
    train = daily([("a", "2020-01-01", 5.0)])
    fallback = MonthClimateMedian({"a": "3"}).fit(train)
    test = daily([("a", "2024-01-01", np.nan), ("a", "2024-01-02", np.nan)])
    assert fallback.fill(np.array([1.0, np.nan]), test).tolist() == [1.0, 5.0]


def test_fallback_needs_a_known_target() -> None:
    """Fitting on missing targets only is an error, not a silent NaN."""
    with pytest.raises(ValueError, match="known target"):
        MonthClimateMedian({}).fit(daily([("a", "2020-01-01", np.nan)]))


def test_every_test_station_has_a_test_climate_type() -> None:
    """The subject's types cover the 14 test stations, two per test type."""
    assert set(TEST_STATION_GROUPS) == TEST_STATION_IDS
    assert sorted(TEST_STATION_GROUPS.values()) == sorted(TEST_CLIMATE_GROUPS * 2)
    assert set(prediction_groups()) >= TEST_STATION_IDS


def test_fallback_module_is_not_listed_as_a_model() -> None:
    """The helper module is infrastructure, not a model."""
    assert "fallback" not in available_models()
