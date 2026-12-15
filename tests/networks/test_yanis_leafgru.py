"""Tests of the hybrid GRU with a differentiable water balance (PyTorch)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import strip_targets
from leafwet.models.yanis_leafgru import LeafGRUModel, water_balance
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009"]
"""Synthetic training stations."""

PARAMS = {
    "hidden_size": 8,
    "num_layers": 1,
    "static_size": 4,
    "property_size": 8,
    "max_epochs": 3,
    "patience": 2,
    "batch_size": 32,
    "device": "cpu",
    "hourly_weight": 0.5,
    "property_weight": 0.001,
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
) -> LeafGRUModel:
    """Fit the hybrid GRU with a fixed seed.

    Args:
        bundles: ``(train, valid)``.
        work_dir: Checkpoint folder.
        flags: Contribution switches.
        **params: Overrides of :data:`PARAMS`.

    Returns:
        The fitted model.
    """
    seed_everything(0)
    return LeafGRUModel({**PARAMS, **params}, flags, seed=0).fit(*bundles, work_dir=work_dir)


@pytest.fixture(scope="module")
def model(bundles: tuple[DataBundle, DataBundle]) -> LeafGRUModel:
    """A fitted model shared by the read-only tests.

    Args:
        bundles: ``(train, valid)``.

    Returns:
        The model.
    """
    return fit(bundles)


def test_water_balance_rain_wets_and_evaporation_dries() -> None:
    """Rain fills the film and later evaporation empties it."""
    net = torch.tensor([[0.5, -0.05, -0.05, -0.05, -0.05, -0.05]], dtype=torch.float32)
    valid = torch.ones_like(net)
    wet, film = water_balance(net, valid, capacity=0.2, wet_film=0.005)
    assert wet[0, 0] == pytest.approx(0.99, abs=1e-5)
    assert film[0, 0] == pytest.approx(0.2)
    assert wet[0, -1] == pytest.approx(0.0)
    assert film[0, -1] == pytest.approx(0.0)


def test_water_balance_resets_after_an_invalid_hour() -> None:
    """An invalid forcing hour resets the film, as in the deterministic simulator (DEC-012)."""
    net = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32)
    valid = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    wet, film = water_balance(net, valid, capacity=0.2, wet_film=0.005)
    assert wet[0, 1] == pytest.approx(0.0)
    assert film[0, 1] == pytest.approx(0.0)
    assert wet[0, 2] == pytest.approx(0.99, abs=1e-5)
    assert film[0, 2] == pytest.approx(0.2)


def test_water_balance_is_differentiable() -> None:
    """The film and wet fractions propagate gradients to the net water input."""
    net = torch.tensor([[0.5, -0.01, -0.01]], dtype=torch.float32, requires_grad=True)
    valid = torch.ones_like(net)
    wet, _ = water_balance(net, valid, capacity=0.2, wet_film=0.005)
    wet.sum().backward()
    assert net.grad is not None
    assert torch.isfinite(net.grad).all()
    assert net.grad.abs().sum() > 0


def test_predictions_are_valid_and_ignore_targets(
    model: LeafGRUModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """One value in [0, 24] per day, identical when ``dh`` and ``h`` are removed."""
    predictions = model.predict(bundles[1])
    assert predictions.shape == (len(bundles[1].daily),)
    assert ((predictions >= 0) & (predictions <= 24)).all()
    np.testing.assert_array_equal(predictions, model.predict(strip_targets(bundles[1])))


def test_learned_properties_stay_in_their_physical_range(
    model: LeafGRUModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """The property head respects the configured bounds and the daily sum is clipped."""
    valid = bundles[1]
    inputs = model._prepare(valid)
    rows = torch.arange(min(8, len(valid.daily)), device=model.device_)
    _, daily, (delta, k_scale, activity) = model._forward(inputs, rows)
    physics = model.physics_
    assert daily.shape == (len(rows),)
    assert ((daily >= 0) & (daily <= 24)).all()
    assert delta.min() >= -physics.max_cooling and delta.max() <= physics.max_heating
    assert (k_scale > 0).all()
    assert activity.min() >= physics.activity_min and activity.max() <= physics.activity_max


def test_missing_inputs_give_finite_predictions(
    model: LeafGRUModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """Days without any weather input are still predicted."""
    valid = bundles[1]
    daily = valid.daily.assign(tm=np.nan, um=np.nan, rr=np.nan)
    hourly = valid.hourly[valid.hourly["date"] != valid.daily["date"].iloc[4]].assign(t=np.nan)
    predictions = model.predict(DataBundle(daily, hourly, valid.stations))
    assert predictions.shape == (len(valid.daily),)
    assert np.isfinite(predictions).all()


def test_daily_context_flag_removes_the_static_branch(
    bundles: tuple[DataBundle, DataBundle],
) -> None:
    """Without daily context the network keeps only the hourly sequence."""
    reduced = fit(bundles, flags={"daily_context": False})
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


def test_save_and_load_round_trip(
    model: LeafGRUModel, bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """A saved model predicts the same after loading."""
    path = model.save(tmp_path / "model.pkl")
    loaded = type(model).load(path)
    np.testing.assert_allclose(loaded.predict(bundles[1]), model.predict(bundles[1]))


def test_final_model_and_cost(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Without validation every epoch runs, and the cost is reported."""
    final = fit((bundles[0], None))
    assert final.fit_info()["epochs_run"] == PARAMS["max_epochs"]
    cost = final.cost_info()
    assert cost["n_parameters"] > 0 and cost["flops_per_sample"] > 0
