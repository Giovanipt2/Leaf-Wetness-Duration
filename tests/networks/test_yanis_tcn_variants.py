"""Tests of the in-network ensemble and of the 1D U-Net (PyTorch, synthetic data)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from leafwet.config import load_experiment_config, load_model_config
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import strip_targets
from leafwet.models.registry import get_model_class
from leafwet.models.yanis_tcn_ensemble import EnsembleTCNNet
from leafwet.models.yanis_unet import UNetBlock
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009"]
"""Synthetic training stations."""

PARAMS = {
    "hidden_channels": 16, "cond_dim": 8, "daily_hidden_dim": 8, "dilations": [1, 2],
    "max_epochs": 2, "patience": 2, "batch_size": 32, "device": "cpu",
}  # fmt: skip
"""Small, fast settings."""

NET = {
    "seq_channels": 5, "static_size": 3, "daily_size": 4, "history_hours": 24,
    "hidden_channels": 16, "cond_dim": 8, "daily_hidden_dim": 8, "kernel_size": 3,
    "dilations": (1, 2), "dropout": 0.0, "max_daily_delta": 6.0, "use_hourly_hurdle": True,
    "use_daily_hurdle": True, "use_daily_calibration": True,
}  # fmt: skip
"""Arguments of a small network."""


@pytest.mark.parametrize("name", ["yanis_tcn_ensemble", "yanis_unet"])
def test_trains_saves_and_predicts_valid_durations(tmp_path: Path, name: str) -> None:
    """Predictions are finite, in [0, 24] and identical after saving and loading."""
    write_station_folder(tmp_path / TRAIN_SUBDIR, STATIONS, [2022, 2023], days_per_year=15)
    bundle = load_train_bundle(tmp_path)
    valid = bundle.filter(stations=STATIONS[2:])
    seed_everything(0)
    cls = get_model_class(name)
    model = cls(PARAMS, {}, seed=0).fit(bundle.filter(stations=STATIONS[:2]), valid)
    values = model.predict(strip_targets(valid))
    assert len(values) == len(valid.daily)
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 24
    assert model.cost_info()["n_parameters"] > 0
    model.save(tmp_path / "model")
    np.testing.assert_array_equal(
        values, cls.load(tmp_path / "model").predict(strip_targets(valid))
    )


def test_members_differ_and_are_averaged() -> None:
    """Training gives one row per member and day; inference gives the mean of the members."""
    torch.manual_seed(0)
    net = EnsembleTCNNet(members=3, **NET)
    inputs = torch.randn(6, 5, 48), torch.randn(6, 3), torch.randn(6, 4)
    with torch.no_grad():
        members = net.train()(*inputs)[0].reshape(3, 6)
        mean = net.eval()(*inputs)[0]
    torch.testing.assert_close(mean, members.mean(dim=0))
    assert (members.std(dim=0) > 1e-4).all()


def test_members_do_not_mix_days_or_members() -> None:
    """A member's prediction for a day depends only on that day and on its own scales."""
    net = EnsembleTCNNet(members=2, **NET).train()
    x = torch.randn(4, 5, 48, requires_grad=True)
    net(x)[0][4 + 1].backward()  # member 1, day 1
    assert (x.grad.abs().sum(dim=(1, 2)) > 0).tolist() == [False, True, False, False]
    assert net.member_x.scale.grad[0].abs().sum() == 0
    assert net.member_x.scale.grad[1].abs().sum() > 0


@pytest.mark.parametrize("hours", [48, 72, 47])
def test_unet_keeps_the_hours_and_sees_the_whole_window(hours: int) -> None:
    """The output has one value per hour, even for odd lengths, with a wide context."""
    block = UNetBlock(16, 4, 3, 3, 0.0)
    x = torch.randn(2, 16, hours, requires_grad=True)
    output = block(x, torch.randn(2, 4))
    assert output.shape == x.shape
    output[:, :, hours // 2].square().sum().backward()
    assert (x.grad.abs().sum(dim=(0, 1)) > 0).sum() >= min(hours, 47)


@pytest.mark.parametrize(
    "name, own, removed",
    [("yanis_tcn_ensemble", "members", set()), ("yanis_unet", "levels", {"dilations"})],
)
def test_experiments_share_the_protocol_and_settings_of_the_cnn(
    name: str, own: str, removed: set[str]
) -> None:
    """Same validation view and same options, except those of the tested part."""
    experiment = load_experiment_config(name)
    assert experiment.view == load_experiment_config("dhruv_tcn_st_v1").view
    ours, reference = load_model_config(experiment.model), load_model_config("dhruv_tcn")
    assert {k: v for k, v in ours.params.items() if k != own} == {
        k: v for k, v in reference.params.items() if k not in removed
    }
    assert ours.flags == reference.flags and ours.data == reference.data
