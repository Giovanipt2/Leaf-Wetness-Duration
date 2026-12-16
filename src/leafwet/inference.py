"""Final models and test predictions of an experiment (``lw predict``, DEC-056).

For each completed seed run of an experiment:

1. the exact model configuration of the run (``config.yaml``) is reloaded, and its training
   length is set to the CV median of the best iterations / epochs recorded in ``meta.json``
   (DEC-025, Phase-5 checklist of DEC-055) — never the ``num_boost_round`` cap;
2. the model is trained on **all** training stations, under the common contract (DEC-052:
   cleaning, flags and regime targets hidden), without a validation bundle;
3. it predicts the test inputs, read by :func:`load_prediction_bundle` from ``test/`` and
   prepared with the same :func:`~leafwet.data.prepare.prepare_inputs` (the test targets are
   empty; test data never enter training, tuning or statistics).

The predictions of the seeds are averaged and clipped to [0, 24].
"""

import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from leafwet.config import DataConfig, ModelConfig, from_dict, read_yaml
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_SUBDIR,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOURLY_SUBDIR,
    STATION_COLUMN,
    TEST_STATION_IDS,
    TEST_SUBDIR,
)
from leafwet.data.loaders import load_train_bundle, read_daily_file, read_hourly_file, read_stations
from leafwet.data.prepare import (
    days_in,
    mask_targets,
    prepare_inputs,
    prepare_training,
    strip_targets,
)
from leafwet.models.registry import get_model_class
from leafwet.registry.run import CONFIG_FILE, RUNS_ROOT, SEED_PREFIX, RunPaths, RunStatus, read_meta
from leafwet.utils.log import get_logger
from leafwet.utils.paths import resolve_repo_path
from leafwet.utils.seeding import seed_everything

logger = get_logger(__name__)

MIN_DH = 0.0
"""Smallest possible daily wetness duration (hours)."""

MAX_DH = 24.0
"""Largest possible daily wetness duration (hours)."""

LENGTH_PARAMETERS = {
    "median_best_iteration": ("num_boost_round", "iterations"),
    "median_best_epoch": ("max_epochs",),
}
"""``meta.json`` median → model parameters that set the training length of the final model."""

EPOCHS_PARAMETER = "max_epochs"
"""Epoch budget of the neural models."""

CV_EPOCHS_PARAMETER = "cv_max_epochs"
"""Epoch budget of the CV runs, kept for the final model when ``max_epochs`` becomes the CV
median: a learning-rate schedule tied to the budget (the TCN's cosine annealing) then follows
the same curve as in cross-validation instead of being compressed into fewer epochs."""


def load_prediction_bundle(
    raw_dir: str | os.PathLike[str], stations: Iterable[str] = TEST_STATION_IDS
) -> DataBundle:
    """Read the test inputs of some stations (prediction only; never training or statistics).

    Args:
        raw_dir: Folder with the competition files (containing ``test/``).
        stations: Stations to read (default: the 14 test stations).

    Returns:
        The bundle (its ``dh`` and ``h`` are empty in the test files).

    Raises:
        ValueError: If a requested station is not in ``test/stations.csv``.
    """
    folder = resolve_repo_path(raw_dir) / TEST_SUBDIR
    station_table = read_stations(folder)
    wanted = sorted({str(station) for station in stations})
    unknown = sorted(set(wanted) - set(station_table[STATION_COLUMN]))
    if unknown:
        raise ValueError(f"stations {unknown} are not in {folder}")
    daily = pd.concat(
        [read_daily_file(folder / DAILY_SUBDIR / f"{s}.csv") for s in wanted], ignore_index=True
    ).sort_values([STATION_COLUMN, DATE_COLUMN], ignore_index=True)
    hourly = pd.concat(
        [read_hourly_file(folder / HOURLY_SUBDIR / f"{s}.csv") for s in wanted], ignore_index=True
    ).sort_values([STATION_COLUMN, DATE_COLUMN, HOUR_COLUMN], ignore_index=True)
    selected = station_table[station_table[STATION_COLUMN].isin(wanted)].reset_index(drop=True)
    return DataBundle(daily, hourly, selected)


def seed_runs(experiment: str, runs_root: str | Path = RUNS_ROOT) -> list[RunPaths]:
    """Completed seed runs of an experiment.

    Args:
        experiment: Experiment name.
        runs_root: Root of the run folders.

    Returns:
        The run folders, sorted by seed.

    Raises:
        ValueError: If the experiment has no completed run.
    """
    folders = sorted(resolve_repo_path(Path(runs_root) / experiment).glob(f"*/{SEED_PREFIX}*"))
    runs = []
    for folder in folders:
        meta = read_meta(RunPaths(folder))
        if meta is not None and meta.get("status") == RunStatus.COMPLETED:
            runs.append(RunPaths(folder))
    if not runs:
        raise ValueError(f"experiment {experiment!r} has no completed run")
    return runs


def final_config(paths: RunPaths) -> ModelConfig:
    """Model configuration of a run with its training length set to the CV median.

    Args:
        paths: Completed run folder.

    Returns:
        The run's configuration, with ``num_boost_round`` / ``iterations`` / ``max_epochs``
        replaced by the median best value of its folds (and ``cv_max_epochs`` holding the CV
        ``max_epochs``).

    Raises:
        ValueError: If the run recorded no median best iteration / epoch while the model has a
            length parameter.
    """
    config = from_dict(ModelConfig, read_yaml(paths.root / CONFIG_FILE))
    meta = read_meta(paths) or {}
    params = dict(config.params)
    lengths = [name for names in LENGTH_PARAMETERS.values() for name in names if name in params]
    for median_key, names in LENGTH_PARAMETERS.items():
        if median_key in meta:
            for name in names:
                if name in params:
                    if name == EPOCHS_PARAMETER:
                        params[CV_EPOCHS_PARAMETER] = params[name]
                    params[name] = max(int(round(float(meta[median_key]))), 1)
                    lengths.remove(name)
    if lengths:
        raise ValueError(f"{paths.root}: no CV median recorded for {lengths}")
    return ModelConfig(name=config.name, params=params, flags=config.flags, data=config.data)


def predict_experiment(
    experiment: str,
    data_config: DataConfig,
    runs_root: str | Path = RUNS_ROOT,
    stations: Iterable[str] = TEST_STATION_IDS,
) -> pd.DataFrame:
    """Train the final model of every seed of an experiment and predict the test stations.

    Args:
        experiment: Experiment name (its completed seed runs define the configurations), or
            several joined by ``+`` (e.g. a configuration whose seeds were trained in two
            experiments, or an ensemble): every run's predictions are averaged.
        data_config: Data configuration (cleaning rules).
        runs_root: Root of the run folders.
        stations: Stations to predict.

    Returns:
        ``station_id``, ``date``, ``dh`` (mean of the seeds, clipped to [0, 24]).
    """
    runs = [run for name in experiment.split("+") for run in seed_runs(name, runs_root)]
    raw_test = load_prediction_bundle(data_config.raw_dir, stations)
    raw_train = load_train_bundle(data_config.raw_dir)
    predictions = []
    for paths in runs:
        config = final_config(paths)
        seed = int((read_meta(paths) or {})["seed"])
        prepared = prepare_training(raw_train, data_config, config.data)
        train = mask_targets(prepared.bundle, days_in(prepared.bundle.daily, prepared.hidden))
        test = strip_targets(prepare_inputs(raw_test, data_config, config.data))
        model_class = get_model_class(config.name)  # imports PyTorch before seeding it
        seed_everything(seed)
        model = model_class(config.params, config.flags, seed)
        model.fit(train, None, work_dir=None)
        values = np.asarray(model.predict(test), dtype=float)
        if len(values) != len(test.daily) or np.isnan(values).any():
            raise ValueError(f"{paths.root}: invalid test predictions")
        logger.info("%s: final model trained and predicted (%s)", paths.root, config.params)
        predictions.append(values)
    daily = raw_test.daily
    return pd.DataFrame(
        {
            STATION_COLUMN: daily[STATION_COLUMN].to_numpy(),
            DATE_COLUMN: daily[DATE_COLUMN].to_numpy(),
            "dh": np.clip(np.mean(predictions, axis=0), MIN_DH, MAX_DH),
        }
    )
