"""End-to-end tests of the family-B GBDT models and of ``lw tune`` on synthetic data."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from leafwet.config import DataConfig, ExperimentConfig, TuneOptions, from_dict, load_model_config
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.prepare import prepare_training
from leafwet.data.splits import Folds, build_folds
from leafwet.training.runner import train_experiment
from leafwet.tuning.search import check_search_space, tune_experiment
from tests.synthetic import write_station_folder

GROUPS = {
    "12232002": "2",
    "33550003": "4",
    "45234009": "3",
    "34154004": "8",
    "49249001": "4",
    "44026001": "outside",
}
"""Synthetic stations (real ids, so the climate file knows them)."""


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> DataBundle:
    """Guarded synthetic training bundle.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        The bundle.
    """
    raw = tmp_path_factory.mktemp("raw")
    write_station_folder(raw / TRAIN_SUBDIR, list(GROUPS), [2022, 2023, 2025], days_per_year=25)
    return load_train_bundle(raw)


@pytest.fixture
def folds() -> Folds:
    """Three folds over the synthetic stations.

    Returns:
        The folds.
    """
    return build_folds(GROUPS, 3, seed=0, holdout_years=(2023, 2025))


@pytest.mark.parametrize(
    ("model", "speed"),
    [
        ("giovani_gbdt_lgbm", {"learning_rate": 0.2, "num_boost_round": 60}),
        ("giovani_gbdt_catboost", {"learning_rate": 0.2, "iterations": 60}),
    ],
)
def test_gbdt_models_train_with_every_option(
    bundle: DataBundle, folds: Folds, tmp_path: Path, model: str, speed: dict
) -> None:
    """Both models run end to end with Huber loss, metric weights and every feature block."""
    overrides = {
        "params": {
            **speed,
            "loss": "huber",
            "huber_delta": 3.0,
            "weights": "metric",
            "outside_weight": 0.5,
            "features": {"night_windows": "astronomical", "extra_physics": True, "lag_days": 3},
        },
        "data": {"regime": "indicator"},
    }
    config = load_model_config(model, overrides=overrides)
    (outcome,) = train_experiment(
        ExperimentConfig(name="exp", model=model),
        config,
        data_config=DataConfig(),
        folds=folds,
        groups=GROUPS,
        load_bundle=lambda: bundle,
        runs_root=str(tmp_path),
    )
    assert outcome.metrics is not None and outcome.metrics["cb_mae_main"] < 24
    history = pd.read_csv(outcome.paths.history)
    # 8 synthetic daily inputs + site, physics, calendar, 3 lag days, smoothing, windows, extras
    assert (history["n_features"] == 59).all() and (history["best_iteration"] >= 1).all()
    assert (history["n_parameters"] > 0).all()


def test_tune_runs_trials_and_trains_nothing_itself(
    bundle: DataBundle, folds: Folds, tmp_path: Path
) -> None:
    """Two trials write the study, trials.csv and best.yaml with valid overrides."""
    experiment = ExperimentConfig(
        name="tune_exp",
        model="giovani_gbdt_lgbm",
        overrides={"params": {"num_boost_round": 40}},
        search={"params.learning_rate": {"type": "float", "low": 0.05, "high": 0.3, "log": True}},
        tune=TuneOptions(trials=2, prune=False),
    )
    model = load_model_config(experiment.model, overrides=experiment.overrides)
    prepared = prepare_training(bundle, DataConfig(), model.data)
    result = tune_experiment(experiment, model, prepared, folds, GROUPS, runs_root=tmp_path)
    assert result.n_trials == 2 and result.best_value < 24
    best = yaml.safe_load((result.folder / "best.yaml").read_text())
    assert 0.05 <= best["overrides"]["params"]["learning_rate"] <= 0.3
    assert best["overrides"]["params"]["num_boost_round"] == 40
    assert (result.folder / "study.db").is_file() and (result.folder / "trials.csv").is_file()
    load_model_config(experiment.model, overrides=result.best_overrides)
    again = tune_experiment(experiment, model, prepared, folds, GROUPS, runs_root=tmp_path)
    assert again.n_trials == 2  # resumed study: nothing left to run


@pytest.mark.parametrize(
    ("search", "message"),
    [
        ({}, "nothing to tune"),
        ({"data.regime": {"type": "categorical", "choices": ["indicator"]}}, "params."),
        ({"params.lr": {"type": "float", "low": 1, "high": 0}}, "low < high"),
        ({"params.lr": {"type": "uniform"}}, "type"),
    ],
)
def test_invalid_search_spaces_are_refused(search: dict, message: str) -> None:
    """Empty spaces, data paths and broken distributions fail before any trial."""
    with pytest.raises(ValueError, match=message):
        check_search_space(search)


def test_experiment_yaml_with_search_and_tune_is_parsed() -> None:
    """The search space and the budget are read from the experiment configuration."""
    experiment = from_dict(
        ExperimentConfig,
        {
            "name": "x",
            "model": "giovani_gbdt_lgbm",
            "search": {"params.num_leaves": {"type": "int", "low": 15, "high": 127}},
            "tune": {"trials": 25, "timeout_minutes": 60},
        },
    )
    assert experiment.tune.trials == 25 and experiment.tune.prune
    assert experiment.search["params.num_leaves"]["high"] == 127


def test_early_stopping_uses_the_mae_and_threads_are_bounded() -> None:
    """Whatever the loss, early stopping watches the MAE; LightGBM gets a bounded thread count."""
    from leafwet.models.giovani_gbdt_catboost import GBDTCatBoost
    from leafwet.models.giovani_gbdt_lgbm import GBDTLightGBM
    from leafwet.utils.threads import default_num_threads

    lgbm = GBDTLightGBM({"loss": "huber", "huber_delta": 3.0})._lgb_params()
    assert lgbm["objective"] == "huber" and lgbm["metric"] == "l1"
    assert 1 <= lgbm["num_threads"] == default_num_threads()
    assert GBDTLightGBM({"num_threads": 2})._lgb_params()["num_threads"] == 2
    catboost = GBDTCatBoost({"loss": "l2"})._catboost_params()
    assert catboost["loss_function"] == "RMSE" and catboost["eval_metric"] == "MAE"
