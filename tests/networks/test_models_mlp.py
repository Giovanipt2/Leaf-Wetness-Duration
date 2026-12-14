"""Tests of the MLP template model (PyTorch)."""

from pathlib import Path

import numpy as np
import pytest

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.models.registry import get_model_class
from leafwet.training.checkpoint import Checkpointer
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009", "34154004"]
"""Synthetic training stations."""

PARAMS = {"hidden_sizes": [8], "max_epochs": 6, "patience": 2, "batch_size": 64, "device": "cpu"}
"""Small, fast settings."""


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


def fit(bundles: tuple[DataBundle, DataBundle], work_dir: Path | None) -> object:
    """Fit the MLP with a fixed seed.

    Args:
        bundles: ``(train, valid)``.
        work_dir: Checkpoint folder.

    Returns:
        The fitted model.
    """
    model_class = get_model_class("baseline_mlp")
    seed_everything(0)
    return model_class(PARAMS, seed=0).fit(bundles[0], bundles[1], work_dir=work_dir)


def test_predicts_finite_values_for_every_row(
    bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """One finite prediction per validation day; best epoch reported from 1."""
    model = fit(bundles, tmp_path)
    predictions = model.predict(bundles[1])
    assert predictions.shape == (len(bundles[1].daily),) and np.isfinite(predictions).all()
    info = model.fit_info()
    assert 1 <= info["best_epoch"] <= info["epochs_run"] <= PARAMS["max_epochs"]


def test_best_checkpoint_is_the_model_used(
    bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """The network holds the weights saved in best.pt."""
    model = fit(bundles, tmp_path)
    best = Checkpointer(tmp_path).load_best()["model"]
    for name, tensor in model.net_.state_dict().items():
        assert (tensor == best[name]).all()


def test_training_is_reproducible(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Same seed, same predictions (temporary checkpoint folders)."""
    first = fit(bundles, None).predict(bundles[1])
    second = fit(bundles, None).predict(bundles[1])
    assert np.array_equal(first, second)


def test_final_model_without_validation(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Without a validation bundle every epoch runs (no early stop on the training loss)."""
    model_class = get_model_class("baseline_mlp")
    seed_everything(0)
    model = model_class(PARAMS, seed=0).fit(bundles[0])
    assert model.fit_info()["epochs_run"] == PARAMS["max_epochs"]


def test_cost_matches_the_architecture(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Parameters and FLOPs of a one-hidden-layer MLP follow the closed-form counts."""
    model = fit(bundles, None)
    n_in, hidden = len(model.feature_names_), PARAMS["hidden_sizes"][0]
    cost = model.cost_info()
    assert cost["n_parameters"] == (n_in * hidden + hidden) + (hidden + 1)
    assert cost["flops_per_sample"] == 2 * (n_in * hidden + hidden * 1)
