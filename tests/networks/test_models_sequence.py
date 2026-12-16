"""End-to-end tests of the sequence models (family E) on synthetic data (PyTorch, CPU)."""

from pathlib import Path

import pandas as pd
import pytest

from leafwet.config import DataConfig, ExperimentConfig, load_model_config
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.splits import build_folds
from leafwet.training.runner import train_experiment
from tests.synthetic import write_station_folder

GROUPS = {"12232002": "2", "33550003": "4", "45234009": "3", "34154004": "8", "44026001": "outside"}
"""Synthetic training stations."""

FAST = {"max_epochs": 2, "patience": 1, "batch_size": 32, "device": "cpu", "window_hours": 24}
"""Tiny training for the tests."""


@pytest.mark.parametrize(
    ("model", "size"),
    [
        ("giovani_seq_gru", {"hidden_size": 8}),
        ("giovani_seq_gru", {"hidden_size": 8, "lookahead_hours": 6}),
        ("giovani_seq_transformer", {"hidden_size": 8, "lookahead_hours": 6}),
    ],
)
def test_sequence_models_run_end_to_end(tmp_path: Path, model: str, size: dict) -> None:
    """Both models train and predict through the runner; predictions are in [0, 24]."""
    raw = tmp_path / "raw"
    write_station_folder(raw / TRAIN_SUBDIR, list(GROUPS), [2022, 2023, 2025], 12)
    bundle = load_train_bundle(raw)
    config = load_model_config(model, overrides={"params": {**FAST, **size}})
    (outcome,) = train_experiment(
        ExperimentConfig(name="exp", model=model),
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


def test_transformer_width_must_split_into_heads() -> None:
    """A width that the heads cannot divide is refused."""
    from leafwet.models.giovani_seq_transformer import SequenceTransformer

    with pytest.raises(ValueError, match="divisible"):
        SequenceTransformer({"hidden_size": 10, "num_heads": 4}).build_encoder(10, 48)
