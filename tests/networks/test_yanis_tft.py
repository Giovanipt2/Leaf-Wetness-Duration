"""Tests of the Temporal Fusion Transformer (PyTorch, synthetic data)."""

from pathlib import Path

import numpy as np
import torch

from leafwet.config import load_experiment_config, load_model_config
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import strip_targets
from leafwet.models.yanis_tft import TFTBlock, TFTModel, VariableSelection
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009"]
"""Synthetic training stations."""

PARAMS = {
    "hidden_channels": 16, "cond_dim": 8, "daily_hidden_dim": 8, "attention_heads": 2,
    "max_epochs": 2, "patience": 2, "batch_size": 32, "device": "cpu",
}  # fmt: skip
"""Small, fast settings."""


def test_trains_and_predicts_valid_durations(tmp_path: Path) -> None:
    """Predictions are finite, in [0, 24] and repeatable."""
    write_station_folder(tmp_path / TRAIN_SUBDIR, STATIONS, [2022, 2023], days_per_year=15)
    bundle = load_train_bundle(tmp_path)
    valid = bundle.filter(stations=STATIONS[2:])
    seed_everything(0)
    model = TFTModel(PARAMS, {}, seed=0).fit(bundle.filter(stations=STATIONS[:2]), valid)
    values = model.predict(strip_targets(valid))
    assert len(values) == len(valid.daily)
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 24
    np.testing.assert_array_equal(values, model.predict(strip_targets(valid)))


def test_layers_keep_the_hours_and_use_every_one() -> None:
    """One output per hour; each output depends on all the hours and on the site."""
    selection, block = VariableSelection(5, 16, 0.0), TFTBlock(16, 4, 2, 0.0)
    x = torch.randn(2, 5, 48, requires_grad=True)
    site = torch.randn(2, 4, requires_grad=True)
    output = block(selection(x), site)
    assert output.shape == (2, 16, 48)
    output[:, :, 30].square().sum().backward()
    assert (x.grad.abs().sum(dim=(0, 1)) > 0).all()
    assert site.grad.abs().sum() > 0


def test_experiment_shares_the_protocol_and_settings_of_the_cnn() -> None:
    """Same validation view, and same options except those of the convolutions."""
    experiment = load_experiment_config("yanis_tft_spatial")
    assert experiment.view == load_experiment_config("dhruv_tcn_spatial_v1").view
    ours, reference = load_model_config(experiment.model), load_model_config("dhruv_tcn")
    assert {k: v for k, v in ours.params.items() if k != "attention_heads"} == {
        k: v for k, v in reference.params.items() if k not in {"kernel_size", "dilations"}
    }
    assert ours.flags == reference.flags and ours.data == reference.data
