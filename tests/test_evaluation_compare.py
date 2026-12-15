"""Tests of the paired station-bootstrap comparison (``lw compare``, DEC-055)."""

import numpy as np
import pandas as pd
import pytest

from leafwet.evaluation.compare import paired_comparison
from leafwet.evaluation.metrics import headline

GROUPS = {"a": "3", "b": "3", "c": "8", "d": "8", "z": "outside"}
"""Two types with two stations each, plus one outside station."""


def oof(errors: dict[str, float], flagged_station: str | None = None) -> pd.DataFrame:
    """OOF frame: 10 days per station, truth 5 h, prediction 5 h + the station's error.

    Args:
        errors: Station → absolute error of every day.
        flagged_station: Station whose days are all flagged.

    Returns:
        The frame.
    """
    rows = []
    for station, error in errors.items():
        for day in pd.date_range("2020-01-01", periods=10):
            rows.append((station, day, 5.0, 5.0 + error, station == flagged_station))
    return pd.DataFrame(rows, columns=["station_id", "date", "dh_true", "dh_pred", "flagged"])


def test_identical_runs_have_no_difference() -> None:
    """The same predictions give a zero difference and a zero-width interval."""
    run = oof({"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.0, "z": 9.0})
    result = paired_comparison(run, run, GROUPS)
    assert result.difference == 0 and result.interval == (0.0, 0.0)
    assert result.metric_a == pytest.approx(headline(run, GROUPS)["cb_mae_main"])


def test_uniformly_better_run_is_detected() -> None:
    """B better by 0.5 h at every station: difference −0.5, B better in every replicate."""
    run_a = oof({"a": 1.0, "b": 2.0, "c": 3.0, "d": 1.0, "z": 9.0})
    run_b = oof({"a": 0.5, "b": 1.5, "c": 2.5, "d": 0.5, "z": 9.0})
    result = paired_comparison(run_a, run_b, GROUPS)
    assert result.difference == pytest.approx(-0.5)
    assert result.share_b_better == 1.0 and result.interval[1] == pytest.approx(-0.5)
    assert list(result.per_type.index) == ["3", "8"]


def test_mixed_station_results_give_a_wide_interval() -> None:
    """Better at one station, worse at its type neighbour: the interval straddles zero."""
    run_a = oof({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})
    run_b = oof({"a": 0.0, "b": 2.0, "c": 1.0, "d": 1.0})
    result = paired_comparison(run_a, run_b, GROUPS, n_bootstrap=500)
    assert result.difference == pytest.approx(0.0)
    assert result.interval[0] < 0 < result.interval[1]


def test_flagged_days_and_old_runs() -> None:
    """Flagged days are left out; runs without the flagged column are refused."""
    run_a = oof({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}, flagged_station="d")
    run_b = oof({"a": 1.0, "b": 1.0, "c": 1.0, "d": 5.0}, flagged_station="d")
    assert paired_comparison(run_a, run_b, GROUPS).difference == 0
    with pytest.raises(ValueError, match="flagged"):
        paired_comparison(run_a.drop(columns="flagged"), run_b, GROUPS)
    np.testing.assert_equal(paired_comparison(run_a, run_b, GROUPS).n_stations, 3)
