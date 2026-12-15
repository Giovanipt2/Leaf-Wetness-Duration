"""Tests of the bidirectional GRU with a sparse mixture-of-experts head (PyTorch)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import strip_targets
from leafwet.models.yanis_bigru import SIMULATOR_INPUTS
from leafwet.models.yanis_bigru_MoE import BiGRUMoEModel, BiGRUMoENetwork
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009"]
"""Synthetic training stations."""

PARAMS = {
    "hidden_size": 8,
    "num_layers": 1,
    "static_size": 4,
    "head_size": 8,
    "num_experts": 8,
    "top_k": 1,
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
) -> BiGRUMoEModel:
    """Fit the MoE GRU with a fixed seed.

    Args:
        bundles: ``(train, valid)``.
        work_dir: Checkpoint folder.
        flags: Contribution switches.
        **params: Overrides of :data:`PARAMS`.

    Returns:
        The fitted model.
    """
    seed_everything(0)
    return BiGRUMoEModel({**PARAMS, **params}, flags, seed=0).fit(*bundles, work_dir=work_dir)


@pytest.fixture(scope="module")
def model(bundles: tuple[DataBundle, DataBundle]) -> BiGRUMoEModel:
    """A fitted model shared by the read-only tests.

    Args:
        bundles: ``(train, valid)``.

    Returns:
        The model.
    """
    return fit(bundles)


def test_predictions_are_valid_and_ignore_targets(
    model: BiGRUMoEModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """One value in [0, 24] per day, identical when ``dh`` and ``h`` are removed."""
    predictions = model.predict(bundles[1])
    assert predictions.shape == (len(bundles[1].daily),)
    assert ((predictions >= 0) & (predictions <= 24)).all()
    np.testing.assert_array_equal(predictions, model.predict(strip_targets(bundles[1])))


def test_eight_experts_and_a_shared_one(model: BiGRUMoEModel) -> None:
    """There are 8 experts, expert 0 is always active and the mixture weights sum to 1."""
    net = model.net_
    assert net.num_experts == 8
    assert len(net.experts) == 8
    hourly = torch.zeros(4, 72, model.n_channels_)
    static = torch.zeros(4, model.n_static_)
    net.eval()
    with torch.no_grad():
        states = net._states(hourly, static)
        router_logits = net.router(states.mean(dim=1))
        routed_scores = router_logits[:, 1:]
        top_scores, top_index = torch.topk(routed_scores, k=net.top_k, dim=1)
        weights = torch.softmax(torch.cat([router_logits[:, :1], top_scores], dim=1), dim=1)
        logits, aux = net.forward_with_aux(hourly, static)
        expert_logits = torch.stack([expert(states) for expert in net.experts], dim=1).squeeze(-1)
    assert weights.shape == (4, net.top_k + 1)
    assert torch.allclose(weights.sum(dim=1), torch.ones(4))
    expected = weights[:, :1] * expert_logits[:, 0]
    expected = expected + (
        weights[:, 1:].unsqueeze(-1)
        * torch.gather(
            expert_logits[:, 1:],
            1,
            top_index.unsqueeze(-1).expand(-1, -1, 24),
        )
    ).sum(dim=1)
    assert torch.allclose(logits, expected, atol=1e-6)
    assert torch.isfinite(aux) and aux > 0


def test_row_order_does_not_matter(
    model: BiGRUMoEModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """Shuffled daily and hourly rows give the same prediction for each day."""
    valid = bundles[1]
    daily = valid.daily.sample(frac=1, random_state=0)
    hourly = valid.hourly.sample(frac=1, random_state=1)
    shuffled = model.predict(DataBundle(daily, hourly, valid.stations))
    np.testing.assert_allclose(shuffled, model.predict(valid)[daily.index], atol=1e-4)


def test_missing_inputs_give_finite_predictions(
    model: BiGRUMoEModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """Days without any weather input are still predicted."""
    valid = bundles[1]
    daily = valid.daily.assign(tm=np.nan, um=np.nan, rr=np.nan)
    hourly = valid.hourly[valid.hourly["date"] != valid.daily["date"].iloc[4]].assign(t=np.nan)
    assert np.isfinite(model.predict(DataBundle(daily, hourly, valid.stations))).all()


def test_flags_select_the_inputs(
    model: BiGRUMoEModel, bundles: tuple[DataBundle, DataBundle]
) -> None:
    """The flags remove the simulator channels and the daily branch."""
    reduced = fit(bundles, flags={"simulator": False, "daily_context": False})
    assert not set(SIMULATOR_INPUTS) & set(model.hourly_names_)
    assert not set(SIMULATOR_INPUTS) & set(reduced.hourly_names_)
    assert reduced.net_.static is None
    assert np.isfinite(reduced.predict(bundles[1])).all()


def test_invalid_expert_settings() -> None:
    """At least two experts are required and ``top_k`` must select routed experts only."""
    with pytest.raises(ValueError):
        BiGRUMoENetwork(10, 4, 8, 1, 4, 8, 0.1, num_experts=1)
    with pytest.raises(ValueError):
        BiGRUMoENetwork(10, 4, 8, 1, 4, 8, 0.1, num_experts=8, top_k=8)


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
