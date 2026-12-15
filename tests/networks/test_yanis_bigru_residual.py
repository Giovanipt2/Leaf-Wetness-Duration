"""Tests of the residual bidirectional GRU (PyTorch) on synthetic data."""

from pathlib import Path

import numpy as np
import pytest
import torch

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import strip_targets
from leafwet.data.simulation import simulation_features
from leafwet.models.yanis_bigru import SIMULATOR_INPUTS
from leafwet.models.yanis_bigru_residual import (
    BiGRUResidualModel,
    simulated_wet_hours,
)
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009"]
"""Synthetic training stations."""

PARAMS = {
    "hidden_size": 8,
    "num_layers": 1,
    "static_size": 4,
    "head_size": 8,
    "max_epochs": 3,
    "patience": 2,
    "batch_size": 32,
    "device": "cpu",
}
"""Small, fast settings."""


@pytest.fixture(scope="module")
def bundles(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataBundle, DataBundle]:
    """Training (2 stations) and validation (1 station) bundles.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        ``(train, valid)``.
    """
    raw = tmp_path_factory.mktemp("raw")
    write_station_folder(raw / TRAIN_SUBDIR, STATIONS, [2022, 2023], days_per_year=30)
    bundle = load_train_bundle(raw)
    return bundle.filter(stations=STATIONS[:2]), bundle.filter(stations=STATIONS[2:])


def fit(
    bundles: tuple[DataBundle, DataBundle],
    work_dir: Path | None = None,
    flags: dict[str, bool] | None = None,
    **params: object,
) -> BiGRUResidualModel:
    """Fit the residual GRU with a fixed seed.

    Args:
        bundles: ``(train, valid)``.
        work_dir: Checkpoint folder.
        flags: Contribution switches.
        **params: Overrides of :data:`PARAMS`.

    Returns:
        The fitted model.
    """
    seed_everything(0)
    return BiGRUResidualModel({**PARAMS, **params}, flags, seed=0).fit(*bundles, work_dir=work_dir)


@pytest.fixture(scope="module")
def model(bundles: tuple[DataBundle, DataBundle]) -> BiGRUResidualModel:
    """A fitted model shared by the read-only tests.

    Args:
        bundles: ``(train, valid)``.

    Returns:
        The model.
    """
    return fit(bundles)


def test_simulator_baseline_is_aligned_with_daily_rows(
    bundles: tuple[DataBundle, DataBundle],
) -> None:
    """The aligned simulator output matches the daily simulation features."""
    valid = bundles[1]
    table = simulation_features(valid.hourly)
    lookup = table.set_index(["station_id", "date"])["sim_wet_hours"]
    expected = [
        lookup.get((station, date), np.nan)
        for station, date in zip(valid.daily["station_id"], valid.daily["date"], strict=True)
    ]
    np.testing.assert_allclose(simulated_wet_hours(valid), expected, equal_nan=True)


def test_prediction_is_simulator_minus_residual(
    model: BiGRUResidualModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """The output is the deterministic simulator minus the network's predicted residual."""
    valid = bundles[1]
    simulated = simulated_wet_hours(valid)
    base = torch.from_numpy(
        np.where(np.isfinite(simulated), simulated, model.sim_fill_).astype(np.float32)
    )
    model.net_.eval()
    with torch.no_grad():
        rows = torch.arange(len(valid.daily))
        residual = model._residual(model._prepare(valid), rows)
        expected = torch.clamp(base - residual, 0.0, 24.0).numpy()
    np.testing.assert_allclose(model.predict(valid), expected, atol=1e-5)


def test_predictions_are_valid_and_ignore_targets(
    model: BiGRUResidualModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """One value in [0, 24] per day, identical when ``dh`` and ``h`` are removed."""
    predictions = model.predict(bundles[1])
    assert predictions.shape == (len(bundles[1].daily),)
    assert ((predictions >= 0) & (predictions <= 24)).all()
    np.testing.assert_array_equal(predictions, model.predict(strip_targets(bundles[1])))


def test_row_order_does_not_matter(
    model: BiGRUResidualModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """Shuffled daily and hourly rows give the same prediction for each day."""
    valid = bundles[1]
    daily = valid.daily.sample(frac=1, random_state=0)
    hourly = valid.hourly.sample(frac=1, random_state=1)
    shuffled = model.predict(DataBundle(daily, hourly, valid.stations))
    np.testing.assert_allclose(shuffled, model.predict(valid)[daily.index], atol=1e-4)


def test_missing_inputs_give_finite_predictions(
    model: BiGRUResidualModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """Days without any weather input are still predicted."""
    valid = bundles[1]
    daily = valid.daily.assign(tm=np.nan, um=np.nan, rr=np.nan)
    hourly = valid.hourly[valid.hourly["date"] != valid.daily["date"].iloc[4]].assign(t=np.nan)
    assert np.isfinite(model.predict(DataBundle(daily, hourly, valid.stations))).all()


def test_hidden_days_do_not_train(bundles: tuple[DataBundle, DataBundle]) -> None:
    """The targets of a day whose ``dh`` is hidden never reach the loss."""
    train, valid = bundles
    daily = train.daily.copy()
    daily.loc[:9, "dh"] = np.nan
    hidden = train.hourly["date"].isin(daily["date"][:10]) & (
        train.hourly["station_id"] == daily["station_id"].iloc[0]
    )
    results = []
    for value in (0.0, 1.0):
        hourly = train.hourly.assign(h=train.hourly["h"].where(~hidden, value))
        changed = DataBundle(daily, hourly, train.stations)
        results.append(fit((changed, valid)).predict(valid))
    np.testing.assert_array_equal(*results)


def test_flags_select_the_inputs(
    model: BiGRUResidualModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """The flags remove the simulator channels and the daily branch."""
    reduced = fit(bundles, flags={"simulator": False, "daily_context": False})
    assert set(SIMULATOR_INPUTS) <= set(model.hourly_names_)
    assert not set(SIMULATOR_INPUTS) & set(reduced.hourly_names_)
    assert reduced.net_.static is None
    assert np.isfinite(reduced.predict(bundles[1])).all()


def test_interrupted_training_resumes_exactly(
    bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """One epoch then a resume gives the same weights as an uninterrupted run."""
    fit(bundles, tmp_path, max_epochs=1)
    resumed = fit(bundles, tmp_path).net_.state_dict()
    for name, tensor in fit(bundles).net_.state_dict().items():
        assert torch.equal(tensor, resumed[name])


def test_final_model_and_cost(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Without validation every epoch runs, and the cost is reported."""
    final = fit((bundles[0], None))
    assert final.fit_info()["epochs_run"] == PARAMS["max_epochs"]
    cost = final.cost_info()
    assert cost["n_parameters"] > 0 and cost["flops_per_sample"] > 0
