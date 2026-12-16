"""Tests of the CNN backbones (PyTorch, synthetic data)."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from leafwet.config import load_experiment_config, load_model_config
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import strip_targets
from leafwet.models.dhruv_tcn import TCNModel
from leafwet.models.yanis_cnn import (
    CNNModel,
    CNNNet,
    clear_sky_radiation,
    net_radiation,
    receptive_field,
)
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009"]
"""Synthetic training stations."""

PARAMS = {
    "hidden_channels": 16, "cond_dim": 8, "daily_hidden_dim": 8, "dilations": [1, 2],
    "max_epochs": 2, "patience": 2, "batch_size": 32, "device": "cpu",
}  # fmt: skip
"""Small, fast settings."""

VARIANTS = {
    "resnet": {"backbone": "resnet", "n_blocks": 2, "block_kernels": [7, 5, 3]},
    "inception": {"backbone": "inception", "n_blocks": 2, "block_kernels": [9, 19, 39]},
    "tcn_bigru": {"gru_hidden": 8},
}
"""Swapped backbones."""


@pytest.fixture(scope="module")
def bundles(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataBundle, DataBundle]:
    """Training (2 stations) and validation (1 station) bundles.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        ``(train, valid)``.
    """
    raw = tmp_path_factory.mktemp("raw")
    write_station_folder(raw / TRAIN_SUBDIR, STATIONS, [2022, 2023], days_per_year=15)
    bundle = load_train_bundle(raw)
    return bundle.filter(stations=STATIONS[:2]), bundle.filter(stations=STATIONS[2:])


def predict(
    cls: type[TCNModel],
    bundles: tuple[DataBundle, DataBundle],
    params: dict[str, object] | None = None,
    flags: dict[str, bool] | None = None,
) -> tuple[TCNModel, np.ndarray]:
    """Fit with a fixed seed and predict the validation station.

    Args:
        cls: Model class.
        bundles: ``(train, valid)``.
        params: Overrides of :data:`PARAMS`.
        flags: Model flags.

    Returns:
        ``(model, predictions)``.
    """
    seed_everything(0)
    model = cls({**PARAMS, **(params or {})}, flags or {}, seed=0).fit(*bundles)
    return model, model.predict(strip_targets(bundles[1]))


def test_default_is_the_reference_cnn(bundles: tuple[DataBundle, DataBundle]) -> None:
    """With the default backbone, the predictions equal those of ``dhruv_tcn``."""
    np.testing.assert_allclose(
        predict(CNNModel, bundles)[1], predict(TCNModel, bundles)[1], rtol=0, atol=1e-6
    )


def test_default_config_matches_the_reference() -> None:
    """Both YAML files share every parameter, flag and data option."""
    ours, reference = load_model_config("yanis_cnn"), load_model_config("dhruv_tcn")
    added = {"backbone", "n_blocks", "block_kernels", "gru_hidden"}
    assert {k: v for k, v in ours.params.items() if k not in added} == reference.params
    assert {k: v for k, v in ours.flags.items() if k not in {"net_radiation", "simulator"}} == (
        reference.flags
    )
    assert ours.flags["net_radiation"] is False
    assert ours.flags["simulator"] is False
    assert ours.data == reference.data


@pytest.mark.parametrize("name", VARIANTS)
def test_variants_predict_valid_durations(
    bundles: tuple[DataBundle, DataBundle], name: str
) -> None:
    """Each backbone trains and predicts finite values in [0, 24]."""
    _, values = predict(CNNModel, bundles, VARIANTS[name])
    assert len(values) == len(bundles[1].daily)
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 24


@pytest.mark.parametrize(
    "backbone, kernels, blocks",
    [("tcn", [7, 5, 3], 4), ("resnet", [7, 5, 3], 4), ("inception", [9, 19, 39], 6)],
)
def test_receptive_field_is_measured_and_at_least_48_hours(
    backbone: str, kernels: list[int], blocks: int
) -> None:
    """The formula equals the reach of the gradient, and every backbone covers 48 h."""
    expected = receptive_field(backbone, 3, [1, 2, 4, 8], blocks, kernels)
    assert expected >= 48
    net = CNNNet(
        backbone=backbone, n_blocks=blocks, block_kernels=kernels, seq_channels=2, static_size=3,
        daily_size=3, history_hours=0, hidden_channels=16, cond_dim=4, daily_hidden_dim=4,
        kernel_size=3, dilations=(1, 2, 4, 8), dropout=0.0, max_daily_delta=6.0,
        use_hourly_hurdle=True, use_daily_hurdle=True, use_daily_calibration=True,
    ).double()  # fmt: skip
    for module in net.modules():  # GroupNorm mixes all hours: remove it to see the convolutions
        for name, child in list(module.named_children()):
            if isinstance(child, nn.GroupNorm):
                setattr(module, name, nn.Identity())
    hours = 2 * expected + 1
    x = torch.randn(1, 2, hours, dtype=torch.float64, requires_grad=True)
    hidden = net.stem(x)
    for block in net.blocks:
        hidden = block(hidden, torch.zeros(1, 4, dtype=torch.float64))
    hidden[0, :, expected].sum().backward()
    reached = np.flatnonzero(x.grad.abs().sum(dim=(0, 1)).numpy())
    assert reached.max() - reached.min() + 1 == expected


def test_hourly_head_is_the_sum_of_probabilities(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Without hurdles and calibration, ``dh`` is the sum of the 24 hourly values."""
    flags = dict.fromkeys(["use_hourly_hurdle", "use_daily_hurdle", "use_daily_calibration"], False)
    model, _ = predict(CNNModel, bundles, flags=flags)
    x = torch.randn(3, len(model.seq_feature_names_), 48)
    daily, _, hourly, _, _ = model.net_.eval()(x)
    assert hourly.shape == (3, 24) and hourly.min() >= 0 and hourly.max() <= 1
    torch.testing.assert_close(daily, hourly.sum(dim=1))


def test_clear_sky_radiation_matches_fao_example() -> None:
    """FAO-56 example 8: Ra = 32.2 MJ m⁻² day⁻¹ at 20° S on 3 September."""
    value = clear_sky_radiation(np.array([-20.0]), np.array([0.0]), np.array([246.0]))
    assert value[0] / 0.75 == pytest.approx(32.2, abs=0.1)


def test_net_radiation_signs() -> None:
    """Clear nights lose energy, more than cloudy ones; sunny hours gain energy."""
    hours = np.arange(1, 25)
    sun = np.where((hours > 6) & (hours < 19), 200.0, 0.0)
    frame = pd.concat(
        pd.DataFrame({"station_id": "a", "date": pd.Timestamp(day), "t": 12.0, "u": 80.0, "rg": rg})
        for day, rg in (("2022-06-20", sun), ("2022-06-21", sun / 10))
    )
    stations = pd.DataFrame({"station_id": ["a"], "latitude": [45.0], "altitude": [100.0]})
    clear, cloudy = net_radiation(frame, stations).reshape(2, 24)
    assert clear[0] < cloudy[0] < 0
    assert clear[12] > 300


@pytest.mark.parametrize(
    "flag, columns",
    [("net_radiation", {"phys_net_rad"}), ("simulator", {"sim_water", "sim_flux", "sim_wet"})],
)
def test_physics_flags_add_only_their_inputs(
    bundles: tuple[DataBundle, DataBundle], flag: str, columns: set[str]
) -> None:
    """Each flag adds exactly its own hourly channels."""
    with_flag, values = predict(CNNModel, bundles, flags={flag: True})
    without, _ = predict(CNNModel, bundles)
    assert set(with_flag.seq_feature_names_) - set(without.seq_feature_names_) == columns
    assert np.isfinite(values).all()


@pytest.mark.parametrize(
    "name", ["history48", "deep48", "resnet", "inception", "hourly_head", "no_physics",
             "net_radiation", "ref_bigru", "ref_seeds12", "tcn_bigru", "simulator"],
)  # fmt: skip
def test_experiments_share_the_protocol(name: str) -> None:
    """Every experiment is valid and uses the validation view of the reference."""
    experiment = load_experiment_config(f"yanis_cnn_{name}")
    assert experiment.view == load_experiment_config("dhruv_tcn_st_v1").view
    load_model_config(experiment.model, overrides=experiment.overrides)
