"""Tests of the baseline models on synthetic data."""

from pathlib import Path

import numpy as np
import pytest

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.models.base import BaseModel
from leafwet.models.registry import get_model_class
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009", "34154004"]
"""Synthetic training stations."""

ROUNDS = 40
"""Maximum boosting rounds in the tests."""


@pytest.fixture(scope="module")
def bundles(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataBundle, DataBundle]:
    """Training (3 stations) and validation (1 station) bundles.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        ``(train, valid)``.
    """
    raw = tmp_path_factory.mktemp("raw")
    write_station_folder(raw / TRAIN_SUBDIR, STATIONS, [2022, 2023], days_per_year=60)
    bundle = load_train_bundle(raw)
    return bundle.filter(stations=STATIONS[:3]), bundle.filter(stations=STATIONS[3:])


def lightgbm(params: dict | None = None) -> BaseModel:
    """Build the LightGBM baseline with small settings.

    Args:
        params: Extra parameters.

    Returns:
        The model.
    """
    base = {"num_boost_round": ROUNDS, "early_stopping_rounds": 5, "min_data_in_leaf": 5}
    return get_model_class("baseline_lightgbm")({**base, **(params or {})}, seed=0)


def test_median_predicts_the_training_median(bundles: tuple[DataBundle, DataBundle]) -> None:
    """The median baseline predicts one constant for every validation day."""
    train, valid = bundles
    model = get_model_class("baseline_median")().fit(train)
    predictions = model.predict(valid)
    assert len(predictions) == len(valid.daily)
    assert np.all(predictions == train.daily["dh"].median())


def test_lightgbm_uses_the_best_iteration(bundles: tuple[DataBundle, DataBundle]) -> None:
    """With a validation bundle, the best iteration is kept and used to predict."""
    train, valid = bundles
    model = lightgbm().fit(train, valid)
    info = model.fit_info()
    assert 1 <= info["best_iteration"] <= ROUNDS
    features_pred = model.predict(valid)
    from leafwet.data.features import daily_features

    expected = model.booster_.predict(
        daily_features(valid, model.feature_names_), num_iteration=info["best_iteration"]
    )
    assert np.allclose(features_pred, expected)


def test_lightgbm_without_validation_trains_every_round(
    bundles: tuple[DataBundle, DataBundle],
) -> None:
    """The final model (no validation fold) trains ``num_boost_round`` trees."""
    train, _ = bundles
    assert lightgbm().fit(train).fit_info()["best_iteration"] == ROUNDS


def test_lightgbm_handles_missing_inputs(bundles: tuple[DataBundle, DataBundle]) -> None:
    """NaN inputs at prediction time still give finite predictions."""
    train, valid = bundles
    model = lightgbm().fit(train, valid)
    holes = DataBundle(valid.daily.assign(tm=np.nan, rr=np.nan), valid.hourly, valid.stations)
    assert np.isfinite(model.predict(holes)).all()


def test_save_and_load_round_trip(bundles: tuple[DataBundle, DataBundle], tmp_path: Path) -> None:
    """A saved model predicts the same after loading."""
    train, valid = bundles
    model = lightgbm().fit(train, valid)
    path = model.save(tmp_path / "model.pkl")
    loaded = type(model).load(path)
    assert np.allclose(loaded.predict(valid), model.predict(valid))


def test_training_is_reproducible(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Same seed, same predictions."""
    train, valid = bundles
    first = lightgbm().fit(train, valid).predict(valid)
    second = lightgbm().fit(train, valid).predict(valid)
    assert np.array_equal(first, second)


def test_lightgbm_cost_counts_only_the_trees_used(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Fewer boosting rounds give fewer nodes and fewer operations per sample."""
    train, _ = bundles
    small = lightgbm({"num_boost_round": 5}).fit(train).cost_info()
    large = lightgbm({"num_boost_round": 20}).fit(train).cost_info()
    assert 0 < small["n_parameters"] < large["n_parameters"]
    assert 0 < small["flops_per_sample"] < large["flops_per_sample"]


def test_median_cost(bundles: tuple[DataBundle, DataBundle]) -> None:
    """The constant model has one parameter and no computation."""
    model = get_model_class("baseline_median")().fit(bundles[0])
    assert model.cost_info() == {"n_parameters": 1, "flops_per_sample": 0}
