"""Tests of the analog k-NN model (task C, DEC-061)."""

import numpy as np
import pandas as pd

from leafwet.data.bundle import DataBundle
from leafwet.models.giovani_analog_knn import AnalogKNN, weighted_median_rows
from tests.test_data_build import make_bundle


def test_weighted_median_rows() -> None:
    """Each row's weighted median follows its weights."""
    values = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    weights = np.array([[1.0, 1.0, 1.0], [0.1, 0.1, 5.0]])
    assert weighted_median_rows(values, weights).tolist() == [2.0, 3.0]


def test_one_neighbour_predicts_the_own_target_of_a_training_day() -> None:
    """With k = 1, a training day is its own nearest neighbour."""
    days = pd.date_range("2020-01-01", periods=30)
    bundle = make_bundle(days)
    rng = np.random.default_rng(0)
    daily = bundle.daily.assign(u9=rng.uniform(0, 24, 30), dh=np.arange(30.0) / 2)
    bundle = DataBundle(daily, bundle.hourly, bundle.stations)
    params = {"n_neighbors": 1, "weighting": "uniform", "features": ["u9", "um", "doy_sin"]}
    model = AnalogKNN(params).fit(bundle)
    predictions = model.predict(bundle)
    assert np.allclose(predictions, daily["dh"].to_numpy())


def test_predictions_cover_every_day_without_nan() -> None:
    """Days with missing inputs are still predicted (median imputation), never NaN."""
    days = pd.date_range("2020-01-01", periods=20)
    bundle = make_bundle(days)
    daily = bundle.daily.assign(dh=np.linspace(0, 24, 20))
    daily.loc[3, "u9"] = np.nan
    bundle = DataBundle(daily, bundle.hourly, bundle.stations)
    model = AnalogKNN({"n_neighbors": 5, "group_weights": {"humidity": 2.0}}).fit(bundle)
    predictions = model.predict(bundle)
    assert len(predictions) == 20 and not np.isnan(predictions).any()
    assert model.cost_info()["n_parameters"] > 0
