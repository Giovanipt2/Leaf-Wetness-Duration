"""Tests of the metric functions on small hand-computed examples."""

import numpy as np
import pandas as pd
import pytest

from leafwet.data.climate import OUTSIDE_GROUP
from leafwet.evaluation.metrics import (
    climate_balanced_mae,
    headline,
    mae,
    per_climate,
    per_month,
    per_station,
    summarise,
)

GROUPS = {"a": "3", "b": "3", "c": "8", "z": OUTSIDE_GROUP}
"""Station → climate group of the examples."""


def oof(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """Build an OOF frame.

    Args:
        rows: ``(station_id, date, dh_true, dh_pred)`` tuples.

    Returns:
        The frame with a parsed ``date``.
    """
    frame = pd.DataFrame(rows, columns=["station_id", "date", "dh_true", "dh_pred"])
    return frame.assign(date=pd.to_datetime(frame["date"]))


@pytest.fixture
def example() -> pd.DataFrame:
    """Errors: station a = 1 h on 3 days, b = 4 h on 1 day, c = 2 h, outside z = 10 h.

    Returns:
        The OOF frame.
    """
    return oof(
        [
            ("a", "2023-01-01", 10.0, 11.0),
            ("a", "2023-01-02", 10.0, 9.0),
            ("a", "2023-02-01", 0.0, 1.0),
            ("b", "2023-01-01", 5.0, 9.0),
            ("c", "2023-01-01", 20.0, 18.0),
            ("z", "2023-01-01", 0.0, 10.0),
        ]
    )


def test_mae_ignores_missing_truth() -> None:
    """Positions with NaN truth are skipped, like Kaggle."""
    assert mae(np.array([1.0, np.nan, 3.0]), np.array([2.0, 100.0, 3.0])) == 0.5


def test_mae_refuses_missing_prediction_and_bad_shapes() -> None:
    """A NaN prediction where the truth exists, or different lengths, raise."""
    with pytest.raises(ValueError):
        mae(np.array([1.0]), np.array([np.nan]))
    with pytest.raises(ValueError):
        mae(np.array([1.0, 2.0]), np.array([1.0]))


def test_per_station_mae_and_bias(example: pd.DataFrame) -> None:
    """Each station gets its own MAE, bias and day count."""
    table = per_station(example, GROUPS).set_index("station_id")
    assert table.loc["a", "mae"] == 1.0 and table.loc["a", "n_days"] == 3
    assert table.loc["a", "bias"] == pytest.approx(1 / 3)
    assert table.loc["b", "mae"] == 4.0 and table.loc["c", "bias"] == -2.0


def test_climate_mae_averages_stations_not_days(example: pd.DataFrame) -> None:
    """Type 3 = mean of station MAEs (1 and 4) = 2.5, not the day-pooled 1.75."""
    table = per_climate(example, GROUPS).set_index("climate")
    assert table.loc["3", "mae"] == 2.5
    assert table.loc["3", "n_stations"] == 2


def test_primary_metric_excludes_outside_stations(example: pd.DataFrame) -> None:
    """Climate-balanced MAE = mean of type 3 (2.5) and type 8 (2.0); outside is ignored."""
    assert climate_balanced_mae(example, GROUPS) == 2.25


def test_summary_reports_outside_and_missing_types(example: pd.DataFrame) -> None:
    """The summary separates the outside score and lists absent test types."""
    summary = summarise(example, GROUPS)
    assert summary["climate_balanced_mae"] == 2.25
    assert summary["outside_mae"] == 10.0
    assert summary["mae"] == pytest.approx((1 + 1 + 1 + 4 + 2 + 10) / 6)
    assert summary["n_stations"] == 4 and summary["n_days"] == 6
    assert summary["missing_test_climates"] == ["1", "2", "4", "5", "7"]


def test_per_month(example: pd.DataFrame) -> None:
    """Months are scored with all stations pooled."""
    table = per_month(example).set_index("month")
    assert table.loc[2, "mae"] == 1.0 and table.loc[1, "n_days"] == 5


def test_station_without_group_raises(example: pd.DataFrame) -> None:
    """Every scored station needs a climate group."""
    with pytest.raises(ValueError, match="without climate group"):
        per_station(example, {"a": "3"})


def test_only_outside_stations_cannot_give_a_primary_metric() -> None:
    """Without any test-type station the primary metric is undefined."""
    frame = oof([("z", "2023-01-01", 0.0, 1.0)])
    with pytest.raises(ValueError, match="test climate type"):
        climate_balanced_mae(frame, GROUPS)


def test_headline_reports_main_clean_and_all_days(example: pd.DataFrame) -> None:
    """Flagged days leave the clean and main metrics; years < 2019 leave the main metric."""
    frame = example.assign(flagged=[False, False, False, True, False, False])
    frame.loc[2, "date"] = pd.Timestamp("2018-02-01")
    numbers = headline(frame, GROUPS)
    assert numbers["climate_balanced_mae"] == pytest.approx(((1 + 4) / 2 + 2) / 2)
    assert numbers["cb_mae_clean"] == pytest.approx((1 + 2) / 2)
    assert numbers["cb_mae_main"] == pytest.approx((1 + 2) / 2)
    assert numbers["n_days_main"] == 4 and numbers["bias_main"] == pytest.approx(2.0)


def test_headline_of_an_old_oof_has_no_main_metric(example: pd.DataFrame) -> None:
    """Without the ``flagged`` column only the all-days numbers exist."""
    numbers = headline(example, GROUPS)
    assert numbers["cb_mae_main"] is None and numbers["cb_mae_clean"] is None
    assert numbers["climate_balanced_mae"] is not None
