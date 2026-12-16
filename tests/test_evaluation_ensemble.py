"""Tests of the MAE ensemble (phase B, DEC-060): exact simplex weights, nested OOF, test files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leafwet.evaluation.ensemble import (
    align_members,
    combine_test_predictions,
    fit_simplex_weights,
    nested_weights,
    row_weights,
)
from leafwet.evaluation.metrics import headline

GROUPS = {"a": "3", "b": "3", "c": "8", "d": "8", "z": "outside"}
"""Four test-type stations and one outside station."""


def member(errors: dict[str, float], seed: int = 0) -> pd.DataFrame:
    """OOF frame with 20 days per station in 2020, truth 5 h, prediction 5 h + error ± noise.

    Args:
        errors: Station → systematic error of the member.
        seed: Seed of the noise.

    Returns:
        The OOF frame (folds by station).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for fold, (station, error) in enumerate(errors.items()):
        for day in pd.date_range("2020-01-01", periods=20):
            rows.append((station, day, 5.0, 5.0 + error + rng.normal(0, 0.1), fold, False))
    columns = ["station_id", "date", "dh_true", "dh_pred", "fold", "flagged"]
    return pd.DataFrame(rows, columns=columns)


def test_weighted_rows_reproduce_the_climate_balanced_mae() -> None:
    """With the row weights, the weighted MAE equals the main-subset ranking metric."""
    oof = member({"a": 1.0, "b": 3.0, "c": 2.0, "d": 0.5, "z": 9.0})
    weights = row_weights(oof, GROUPS)
    error = (oof["dh_pred"] - oof["dh_true"]).abs().to_numpy()
    weighted = float((weights * error).sum() / weights.sum())
    assert weighted == pytest.approx(headline(oof, GROUPS)["cb_mae_main"])
    assert weights[oof["station_id"].eq("z").to_numpy()].sum() == 0


def test_simplex_weights_pick_the_exact_member() -> None:
    """A perfect member gets weight 1; complementary errors are averaged."""
    truth = np.zeros(100)
    exact = np.c_[np.ones(100), np.zeros(100), np.full(100, 2.0)]  # unique optimum
    weights = fit_simplex_weights(exact, truth, np.ones(100))
    assert weights[1] == pytest.approx(1.0) and weights.sum() == pytest.approx(1.0)
    opposite = np.c_[np.ones(100), np.full(100, -1.0)]
    assert np.allclose(fit_simplex_weights(opposite, truth, np.ones(100)), [0.5, 0.5])


def test_nested_ensemble_is_honest_and_not_worse_than_its_best_member() -> None:
    """Weights of a fold come from the other folds; the honest OOF beats the weaker member."""
    good = member({"a": 0.2, "b": 0.3, "c": -0.2, "d": 0.1, "z": 0.0}, seed=1)
    bad = member({"a": 2.0, "b": -2.0, "c": 1.5, "d": -1.0, "z": 0.0}, seed=2)
    frame = align_members({"good": good, "bad": bad})
    result = nested_weights(frame, ["good", "bad"], GROUPS)
    assert set(result.fold_weights) == {0, 1, 2, 3, 4}
    assert result.final_weights[0] > result.final_weights[1]
    ensemble = headline(result.oof, GROUPS)["cb_mae_main"]
    assert ensemble < headline(bad, GROUPS)["cb_mae_main"]
    mean = nested_weights(frame, ["good", "bad"], GROUPS, method="mean")
    assert mean.final_weights == [0.5, 0.5]


def test_members_need_the_flagged_column() -> None:
    """Runs older than the contract cannot join an ensemble."""
    with pytest.raises(ValueError, match="flagged"):
        align_members({"old": member({"a": 1.0}).drop(columns="flagged")})


def test_test_files_are_combined_with_the_final_weights(tmp_path: Path) -> None:
    """The ensemble test file is the weighted mean of the members' files, in any id order."""
    first = pd.DataFrame({"id": ["s_1", "s_2"], "dh": [2.0, 10.0]})
    second = pd.DataFrame({"id": ["s_2", "s_1"], "dh": [20.0, 4.0]})
    files = [tmp_path / "a.csv", tmp_path / "b.csv"]
    first.to_csv(files[0], index=False)
    second.to_csv(files[1], index=False)
    combined = combine_test_predictions(files, [0.75, 0.25])
    assert combined["dh"].tolist() == [2.5, 12.5]
