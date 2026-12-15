"""Tests of the loss mapping and of the sample-weight schemes (DEC-035, DEC-054)."""

import numpy as np
import pandas as pd
import pytest

from leafwet.evaluation.metrics import headline
from leafwet.training.objectives import (
    catboost_loss,
    lightgbm_objective,
    sample_weights,
    validation_weights,
)

GROUPS = {"a": "8", "b": "8", "c": "1", "z": "outside"}
"""Two stations of type 8, one of type 1, one outside."""

STATIONS = pd.Series(["a"] * 4 + ["b"] * 2 + ["c"] * 1 + ["z"] * 3)
"""Training rows: a 4 days, b 2 days, c 1 day, z 3 days."""


def test_losses_map_to_each_library() -> None:
    """l1 / huber(δ) / l2 become the matching LightGBM and CatBoost objectives."""
    assert lightgbm_objective({}) == {"objective": "l1"}
    assert lightgbm_objective({"loss": "huber", "huber_delta": 3}) == {
        "objective": "huber",
        "alpha": 3.0,
    }
    assert catboost_loss({"loss": "l2"}) == "RMSE" and catboost_loss({}) == "MAE"
    assert catboost_loss({"loss": "huber", "huber_delta": 1.0}) == "Huber:delta=1.0"
    with pytest.raises(ValueError, match="loss"):
        lightgbm_objective({"loss": "mae"})


def per_station(weights: np.ndarray) -> pd.Series:
    """Total weight of each station.

    Args:
        weights: Row weights aligned with :data:`STATIONS`.

    Returns:
        Station → total weight.
    """
    return pd.Series(weights).groupby(STATIONS.to_numpy()).sum()


def test_weight_schemes() -> None:
    """Each scheme gives the documented balance, always with mean 1."""
    none = sample_weights(STATIONS, GROUPS, {})
    assert np.allclose(none, 1.0)
    station = per_station(sample_weights(STATIONS, GROUPS, {"weights": "station"}))
    assert np.allclose(station, station.iloc[0])
    metric = per_station(sample_weights(STATIONS, GROUPS, {"weights": "metric"}))
    assert np.isclose(metric["a"] + metric["b"], metric["c"])  # each type weighs the same
    assert np.isclose(metric["a"], metric["b"])
    sqrt = sample_weights(STATIONS, GROUPS, {"weights": "sqrt_station"})
    assert np.isclose(sqrt.mean(), 1.0) and sqrt[0] < sqrt[6]


def test_outside_weight_scales_outside_stations() -> None:
    """outside_weight = 0 removes the outside station from the loss."""
    weights = sample_weights(STATIONS, GROUPS, {"weights": "station", "outside_weight": 0.0})
    assert np.allclose(weights[-3:], 0.0) and np.isclose(weights.mean(), 1.0)
    with pytest.raises(ValueError, match="outside_weight"):
        sample_weights(STATIONS, GROUPS, {"outside_weight": -1})


def test_unknown_scheme_is_refused() -> None:
    """A typo in the scheme fails loudly."""
    with pytest.raises(ValueError, match="weights"):
        sample_weights(STATIONS, GROUPS, {"weights": "climate"})


def test_weighted_validation_mae_is_the_climate_balanced_mae() -> None:
    """With the validation weights, the weighted MAE equals the ranking metric."""
    errors = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 6.0, 2.0, 2.0, 2.0])
    frame = pd.DataFrame(
        {
            "station_id": STATIONS,
            "date": pd.date_range("2020-01-01", periods=len(STATIONS)),
            "dh_true": 0.0,
            "dh_pred": errors,
            "flagged": False,
        }
    )
    weights = validation_weights(STATIONS, GROUPS)
    weighted = float((weights * errors).sum() / weights.sum())
    assert weighted == pytest.approx(headline(frame, GROUPS)["cb_mae_main"])
    assert np.allclose(weights[-3:], 0.0)
