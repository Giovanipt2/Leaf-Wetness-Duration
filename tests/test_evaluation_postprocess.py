"""Tests of the MAE post-processing (phase A, DEC-060): median map, snap to 0 h, nested fit."""

import numpy as np
import pandas as pd
import pytest

from leafwet.evaluation.metrics import headline
from leafwet.evaluation.postprocess import (
    fit_median_map,
    fit_snap,
    nested_postprocess,
    weighted_median,
)

GROUPS = {"a": "3", "b": "3", "c": "8", "d": "8"}
"""Four test-type stations."""


def test_weighted_median() -> None:
    """The weighted median follows the weights, not the count of values."""
    assert weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert weighted_median(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.1, 5.0])) == 3.0


def test_median_map_is_monotone_and_maps_low_predictions_to_zero() -> None:
    """Days predicted ~1 h that are mostly dry map to 0; the map never decreases."""
    rng = np.random.default_rng(0)
    predictions = rng.uniform(0, 20, 4000)
    truth = np.where(predictions < 2, 0.0, predictions + rng.normal(0, 1, 4000))
    median_map = fit_median_map(predictions, truth, np.ones(4000))
    assert np.all(np.diff(median_map.values) >= 0)
    assert median_map.apply(np.array([1.0]))[0] == pytest.approx(0.0, abs=0.3)
    assert median_map.apply(np.array([15.0]))[0] == pytest.approx(15.0, abs=1.0)


def test_snap_threshold_is_found_when_it_helps() -> None:
    """Truth 0 below 1.5 h of prediction: the best threshold is near 1.5 h; none if useless."""
    predictions = np.linspace(0, 10, 1001)
    truth = np.where(predictions < 1.5, 0.0, predictions)
    assert fit_snap(predictions, truth, np.ones_like(truth)) == pytest.approx(1.5, abs=0.11)
    assert fit_snap(predictions, predictions, np.ones_like(truth)) == 0.0


def test_nested_postprocess_corrects_a_biased_model_honestly() -> None:
    """A model predicting 1 h too much everywhere is corrected on each fold from the others."""
    rows = []
    rng = np.random.default_rng(1)
    for fold, station in enumerate(GROUPS):
        for day in pd.date_range("2020-01-01", periods=200):
            truth = float(rng.uniform(0, 20))
            rows.append((station, day, truth, truth + 1.0 + rng.normal(0, 0.2), fold, False))
    columns = ["station_id", "date", "dh_true", "dh_pred", "fold", "flagged"]
    oof = pd.DataFrame(rows, columns=columns)
    corrected, final, thresholds = nested_postprocess(oof, GROUPS, "map")
    before = headline(oof, GROUPS)["cb_mae_main"]
    after = headline(corrected, GROUPS)["cb_mae_main"]
    assert after < before / 2 and set(thresholds) == {0, 1, 2, 3}
    assert final.apply(np.array([11.0]))[0] == pytest.approx(10.0, abs=0.5)
