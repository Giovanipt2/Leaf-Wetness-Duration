"""Tests of the dilated temporal convolutional network (PyTorch) on synthetic data."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from leafwet.config import DataConfig, ExperimentConfig, load_model_config
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.splits import build_folds
from leafwet.models.yanis_tcn import TCNEncoder, receptive_field
from leafwet.training.runner import train_experiment
from tests.synthetic import write_station_folder

GROUPS = {
    "12232002": "2",
    "33550003": "4",
    "45234009": "3",
    "34154004": "8",
    "44026001": "outside",
}
"""Synthetic training stations."""

FAST = {
    "max_epochs": 2,
    "patience": 1,
    "batch_size": 32,
    "device": "cpu",
    "window_hours": 24,
    "hidden_size": 8,
    "num_layers": 2,
}
"""Tiny training settings."""

RECEPTIVE_FIELD = 125
"""Receptive field of the default 5-block, kernel-3 network (hours)."""


def test_default_receptive_field_covers_the_default_window() -> None:
    """Five kernel-3 blocks cover the 72 h look-back plus the 24 h of D."""
    assert receptive_field(3, 5) == RECEPTIVE_FIELD
    assert RECEPTIVE_FIELD >= 72 + 24
    with pytest.raises(ValueError, match="kernel_size"):
        receptive_field(0, 5)
    with pytest.raises(ValueError, match="num_layers"):
        receptive_field(3, -1)


def _encoder(causal: bool) -> TCNEncoder:
    """Small five-block encoder covering the 96-step window.

    Args:
        causal: Whether convolutions only read current and earlier hours.

    Returns:
        The encoder in eval mode.
    """
    return TCNEncoder(
        hidden=6,
        num_layers=5,
        kernel_size=3,
        dropout=0.0,
        causal=causal,
    ).eval()


def test_causal_encoder_ignores_future_hours() -> None:
    """Earlier encoder outputs stay unchanged when the last hour of the window is perturbed."""
    torch.manual_seed(0)
    net = _encoder(causal=True)
    steps = torch.randn(1, 96, 6)
    with torch.no_grad():
        before = net(steps)
        changed = steps.clone()
        changed[:, -1] += 10.0
        after = net(changed)
    assert torch.allclose(after[:, :-1], before[:, :-1], atol=1e-6)
    assert not torch.allclose(after[:, -1], before[:, -1], atol=1e-6)


def test_non_causal_encoder_reads_future_hours() -> None:
    """Symmetric padding lets the last hour of the window influence the start of day D."""
    torch.manual_seed(0)
    net = _encoder(causal=False)
    steps = torch.randn(1, 96, 6)
    with torch.no_grad():
        before = net(steps)
        changed = steps.clone()
        changed[:, -1] += 10.0
        after = net(changed)
    assert not torch.allclose(after[:, -24], before[:, -24], atol=1e-6)


def test_non_causal_requires_an_odd_kernel() -> None:
    """Symmetric padding has no unique centre for an even kernel size."""
    with pytest.raises(ValueError, match="odd kernel_size"):
        TCNEncoder(hidden=6, num_layers=2, kernel_size=2, dropout=0.0, causal=False)


def test_tcn_runs_end_to_end(tmp_path: Path) -> None:
    """The TCN trains and predicts through the runner; predictions are in [0, 24]."""
    raw = tmp_path / "raw"
    write_station_folder(raw / TRAIN_SUBDIR, list(GROUPS), [2022, 2023, 2025], 12)
    bundle = load_train_bundle(raw)
    config = load_model_config("yanis_tcn", overrides={"params": FAST})
    (outcome,) = train_experiment(
        ExperimentConfig(name="exp", model="yanis_tcn"),
        config,
        data_config=DataConfig(),
        folds=build_folds(GROUPS, 3, seed=0, holdout_years=(2023, 2025)),
        groups=GROUPS,
        load_bundle=lambda: bundle,
        runs_root=str(tmp_path / "runs"),
    )
    assert outcome.metrics is not None and outcome.metrics["cb_mae_main"] < 24
    oof = pd.read_parquet(outcome.paths.oof / "predictions.parquet")
    assert oof["dh_pred"].between(0, 24).all()
    history = pd.read_csv(outcome.paths.history)
    assert (history["best_epoch"] >= 1).all() and (history["n_parameters"] > 0).all()
