"""Tests of the calibrated and hybrid leaf simulators (PyTorch, synthetic data)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from leafwet.config import load_experiment_config
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import strip_targets
from leafwet.models.yanis_hybrid_sim import CONSTANTS, CalibratedLeaf, HybridSimulatorModel
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009"]
"""Synthetic training stations."""

PARAMS = {"max_epochs": 3, "patience": 2, "batch_size": 32, "device": "cpu"}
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
    bundles: tuple[DataBundle, DataBundle | None],
    corrected: bool = True,
    work_dir: Path | None = None,
    **params: object,
) -> HybridSimulatorModel:
    """Fit a model with a fixed seed.

    Args:
        bundles: ``(train, valid)``.
        corrected: Value of the flag ``flux_correction``.
        work_dir: Checkpoint folder.
        **params: Overrides of :data:`PARAMS`.

    Returns:
        The fitted model.
    """
    seed_everything(0)
    model = HybridSimulatorModel({**PARAMS, **params}, {"flux_correction": corrected}, seed=0)
    return model.fit(*bundles, work_dir=work_dir)


@pytest.fixture(scope="module", params=[False, True], ids=["calibrated", "hybrid"])
def model(
    request: pytest.FixtureRequest, bundles: tuple[DataBundle, DataBundle]
) -> HybridSimulatorModel:
    """Each fitted version, shared by the read-only tests.

    Args:
        request: Pytest request holding the flag.
        bundles: ``(train, valid)``.

    Returns:
        The model.
    """
    return fit(bundles, corrected=request.param)


def leaf(correction_size: int = 0) -> CalibratedLeaf:
    """Untrained leaf with default limits.

    Args:
        correction_size: Width of the correction network.

    Returns:
        The module; the correction reads hourly channels 0–1 and daily input 0.
    """
    return CalibratedLeaf([0, 1], [0], 0.2, 0.1, 6.0, 15.0, correction_size, 2.0, 1.0)


def simulate(
    net: CalibratedLeaf, **weather: object
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 48 hours of weather: mild, dry and windy at 1 m/s unless overridden.

    Args:
        net: Leaf.
        **weather: ``t``, ``u``, ``rr``, ``vt``, ``i5`` or ``valid`` (scalar or 48 values).

    Returns:
        Output of the leaf for one sequence.
    """
    columns = {"t": 15.0, "u": 60.0, "rr": 0.0, "vt": 3.6, "i5": 15.0, "valid": 1.0, **weather}
    physics = np.stack([np.broadcast_to(value, 48) for value in columns.values()], axis=1)
    tensor = torch.tensor(physics, dtype=torch.float32).unsqueeze(0)
    return net(torch.ones(1, 48, 2), torch.ones(1, 1), tensor)


def test_constants_start_at_the_physical_values() -> None:
    """The raw parameters at zero give the documented starting point."""
    net = leaf()
    for name, value in CONSTANTS.items():
        assert net.constant(name).item() == pytest.approx(value, rel=1e-5)


def test_mechanisms() -> None:
    """Dry air is dry; a cooled leaf in humid air is wet; rain persists and the film is capped."""
    assert simulate(leaf())[1].item() < 1
    assert simulate(leaf(), u=90.0, i5=12.0)[1].item() > 22
    rain = np.zeros(48)
    rain[23] = 10.0
    _, after_rain, film = simulate(leaf(), u=94.0, rr=rain)
    assert after_rain.item() > simulate(leaf(), u=94.0)[1].item() + 2
    assert film.max().item() == pytest.approx(0.2)


def test_wrongly_dry_and_wrongly_full_hours_have_a_gradient() -> None:
    """The flaw of a hard clamp: an empty or full film must still send an error signal."""
    for weather in ({}, {"rr": 10.0}):
        net = leaf()
        simulate(net, **weather)[0].sum().backward()
        assert net.raw["conductance"].grad.abs().item() > 1e-3


def test_correction_starts_at_the_physics() -> None:
    """The untrained correction changes nothing."""
    expected = simulate(leaf(), u=92.0, i5=13.5)[1]
    torch.testing.assert_close(simulate(leaf(16), u=92.0, i5=13.5)[1], expected)


def test_missing_hours_reset_the_film_and_use_the_missing_rate() -> None:
    """An hour without weather empties the film (DEC-012) and gets the learned rate."""
    valid = np.ones(48)
    valid[30] = 0
    logits, _, film = simulate(leaf(), rr=1.0, valid=valid)
    assert film[0, 30].item() == 0
    assert torch.sigmoid(logits[0, 6]).item() == pytest.approx(CONSTANTS["missing_rate"])


def test_predictions_are_valid_and_ignore_targets(
    model: HybridSimulatorModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """One value in [0, 24] per day, identical when ``dh`` and ``h`` are removed."""
    predictions = model.predict(bundles[1])
    assert predictions.shape == (len(bundles[1].daily),)
    assert ((predictions >= 0) & (predictions <= 24)).all()
    np.testing.assert_array_equal(predictions, model.predict(strip_targets(bundles[1])))


def test_training_moves_the_constants_and_reports_them(model: HybridSimulatorModel) -> None:
    """The calibrated constants change, stay in range and reach the run history."""
    info = model.fit_info()
    assert {f"const_{name}" for name in CONSTANTS} <= set(info)
    assert info["const_conductance"] != pytest.approx(CONSTANTS["conductance"], rel=1e-4)
    assert 0.8 < info["const_activity"] < 1.0


def test_size_of_each_version(model: HybridSimulatorModel) -> None:
    """Ten constants alone, a few hundred parameters with the correction."""
    parameters = model.cost_info()["n_parameters"]
    if model.flags["flux_correction"]:
        assert 100 < parameters < 1000
    else:
        assert parameters == len(CONSTANTS) == 10


def test_site_is_never_read(
    model: HybridSimulatorModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """Moving the station changes no prediction."""
    daily, hourly, stations = bundles[1].daily, bundles[1].hourly, bundles[1].stations
    moved = stations.assign(altitude=2000.0, longitude=5.0)
    np.testing.assert_array_equal(
        model.predict(DataBundle(daily, hourly, moved)), model.predict(bundles[1])
    )


def test_missing_inputs_give_finite_predictions(
    model: HybridSimulatorModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """Days without any weather input are still predicted."""
    valid = bundles[1]
    hourly = valid.hourly[valid.hourly["date"] != valid.daily["date"].iloc[4]].assign(t=np.nan)
    predictions = model.predict(DataBundle(valid.daily.assign(tm=np.nan), hourly, valid.stations))
    assert np.isfinite(predictions).all()


def test_interrupted_training_resumes_exactly(
    bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """One epoch then a resume gives the same weights as an uninterrupted run."""
    fit(bundles, work_dir=tmp_path, max_epochs=1)
    resumed = fit(bundles, work_dir=tmp_path).net_.state_dict()
    for name, tensor in fit(bundles).net_.state_dict().items():
        assert torch.equal(tensor, resumed[name])


def test_save_and_load_round_trip(
    model: HybridSimulatorModel, bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """A saved model predicts the same after loading."""
    loaded = type(model).load(model.save(tmp_path / "model.pkl"))
    np.testing.assert_allclose(loaded.predict(bundles[1]), model.predict(bundles[1]))


def test_final_model_trains_every_epoch(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Without validation every epoch runs."""
    assert fit((bundles[0], None)).fit_info()["epochs_run"] == PARAMS["max_epochs"]


def test_experiments_select_the_two_versions() -> None:
    """The two committed experiments differ by the flag only."""
    hybrid = load_experiment_config("yanis_hybrid_sim")
    calibrated = load_experiment_config("yanis_calibrated_sim")
    assert hybrid.overrides == {}
    assert calibrated.overrides == {"flags": {"flux_correction": False}}
