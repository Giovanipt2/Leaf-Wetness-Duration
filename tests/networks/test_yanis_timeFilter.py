# ruff: noqa: N999 -- mirrors the camelCase model module yanis_timeFilter.
"""Tests of the TimeFilter graph model (PyTorch) on synthetic data."""

import pickle
from pathlib import Path

import pandas as pd
import pytest
import torch

from leafwet.config import DataConfig, ExperimentConfig, load_model_config
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.splits import build_folds
from leafwet.models.registry import get_model_class
from leafwet.models.yanis_timeFilter import (
    PatchRouter,
    TimeFilterModel,
    TimeFilterNet,
    region_masks,
)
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
    "batch_size": 16,
    "device": "cpu",
    "window_hours": 24,
    "hidden_size": 8,
    "num_heads": 2,
    "num_layers": 1,
    "patch_len": 12,
}
"""Tiny training settings."""


def test_region_masks_partition_off_diagonal_edges() -> None:
    """Temporal, spatial and spatial-temporal regions partition all non-self edges."""
    masks = region_masks(2, 3)
    assert masks.shape == (6, 3, 6)
    off_diagonal = torch.ones(6, 6) - torch.eye(6)
    assert torch.equal(masks.sum(dim=1), off_diagonal)
    assert masks[0, 0, 1:3].tolist() == [1.0, 1.0]
    assert masks[0, 1, 3].item() == 1.0
    assert masks[0, 2, 4:6].tolist() == [1.0, 1.0]
    with pytest.raises(ValueError, match="n_channels"):
        region_masks(0, 3)
    with pytest.raises(ValueError, match="n_patches"):
        region_masks(2, 0)


def test_router_selects_normalised_gates_and_finite_aux_loss() -> None:
    """Top-p routing keeps at least one expert per patch and normalises the weights."""
    torch.manual_seed(0)
    router = PatchRouter(n_nodes=4, top_p=0.5).eval()
    adjacency = torch.randn(2, 2, 4, 4)
    gates, aux_loss = router(adjacency)
    assert gates.shape == (2, 2, 4, 3)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(2, 2, 4), atol=1e-6)
    assert ((gates > 0).sum(dim=-1) >= 1).all()
    assert ((gates > 0).sum(dim=-1) <= 3).all()
    assert torch.isfinite(aux_loss) and aux_loss.item() >= 0
    with pytest.raises(ValueError, match="top_p"):
        PatchRouter(n_nodes=4, top_p=0.0)


def _net(patch_len: int = 16, length: int = 48) -> TimeFilterNet:
    """Small two-block TimeFilter network in eval mode.

    Args:
        patch_len: Patch length in hours.
        length: Window length in hours.

    Returns:
        The network.
    """
    return TimeFilterNet(
        n_channels=5,
        n_context=3,
        hidden=8,
        length=length,
        patch_len=patch_len,
        num_layers=2,
        num_heads=2,
        feedforward_factor=2,
        alpha=0.5,
        top_p=0.5,
        dropout=0.1,
    ).eval()


def test_timefilter_net_forward_shape_bounds_and_pickle() -> None:
    """The network returns 24 fractions, a finite routing loss and is picklable."""
    torch.manual_seed(0)
    net = _net()
    steps = torch.randn(2, 48, 5)
    context = torch.randn(2, 3)
    with torch.no_grad():
        fractions = net(steps, context)
    assert fractions.shape == (2, 24)
    assert fractions.ge(0).all() and fractions.le(1).all()
    assert net.aux_loss is not None and torch.isfinite(net.aux_loss)
    assert isinstance(pickle.dumps(net), bytes)
    with pytest.raises(ValueError, match="hourly channels"):
        net(torch.randn(2, 48, 4), context)
    with pytest.raises(ValueError, match="window"):
        net(torch.randn(2, 40, 5), context)
    with pytest.raises(ValueError, match="context"):
        net(steps, torch.randn(2, 2))


def test_timefilter_net_pads_a_non_multiple_window() -> None:
    """A 40-hour window with 16-hour patches is left-padded to 3 patches."""
    net = _net(patch_len=16, length=40)
    assert net.n_patches == 3 and net.pad_hours == 8
    with torch.no_grad():
        fractions = net(torch.randn(1, 40, 5), torch.randn(1, 3))
    assert fractions.shape == (1, 24)


def test_timefilter_model_is_registered_and_validates_heads() -> None:
    """The model config loads and hidden_size must split into heads."""
    config = load_model_config("yanis_timeFilter")
    assert config.name == "yanis_timeFilter"
    assert get_model_class("yanis_timeFilter") is TimeFilterModel
    model = TimeFilterModel({"hidden_size": 10, "num_heads": 4})
    with pytest.raises(ValueError, match="divisible"):
        model.build_network(5, 3, 10, 48)


def test_timefilter_runs_end_to_end(tmp_path: Path) -> None:
    """TimeFilter trains and predicts through the runner; predictions are in [0, 24]."""
    raw = tmp_path / "raw"
    write_station_folder(raw / TRAIN_SUBDIR, list(GROUPS), [2022, 2023, 2025], 12)
    bundle = load_train_bundle(raw)
    config = load_model_config("yanis_timeFilter", overrides={"params": FAST})
    (outcome,) = train_experiment(
        ExperimentConfig(name="exp", model="yanis_timeFilter"),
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
