"""``lw tune``: Optuna search of continuous hyperparameters on the common folds (DEC-048).

The objective of a trial is the ranking metric ``cb_mae_main`` of a full spatial (or
spatio-temporal) CV, computed exactly as ``lw train`` would: same prepared data (DEC-052), same
folds, same masks, same seed. After each fold the metric of the folds done so far is reported, so
the median pruner stops unpromising trials early. The search space lives in the experiment YAML
(``search``, dotted paths under ``params.``); structural choices (regime, loss, weights, features)
are compared explicitly by the greedy stages (DEC-046), not searched here, and ``data.*`` paths are
refused (the data are prepared once per study).

Outputs in ``runs/<experiment>/tuning/``: ``study.db`` (Optuna storage, resumable, git-ignored),
``trials.csv`` and ``best.yaml`` (committed). The best configuration is then trained as a normal
run of the experiment (``lw train`` artefacts: OOF, eval, cost).
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import yaml

from leafwet.config import (
    ExperimentConfig,
    ModelConfig,
    config_to_dict,
    from_dict,
    merge_strict,
)
from leafwet.data.constants import DAILY_TARGET, DATE_COLUMN, FLAGGED_COLUMN, STATION_COLUMN
from leafwet.data.prepare import PreparedData, flagged_column, strip_targets
from leafwet.data.splits import Folds
from leafwet.evaluation.metrics import PRED_COLUMN, TRUE_COLUMN, main_rows, summarise
from leafwet.models.registry import get_model_class
from leafwet.registry.run import RUNS_ROOT
from leafwet.training.runner import check_predictions, fold_bundles
from leafwet.utils.io import atomic_write_text
from leafwet.utils.log import get_logger
from leafwet.utils.paths import resolve_repo_path
from leafwet.utils.seeding import seed_everything

logger = get_logger(__name__)

TUNING_DIR = "tuning"
"""Folder of the tuning artefacts inside ``runs/<experiment>/``."""

STUDY_FILE = "study.db"
"""Optuna storage (SQLite)."""

TRIALS_FILE = "trials.csv"
"""Table of every trial."""

BEST_FILE = "best.yaml"
"""Best parameters and value."""

PARAMS_PREFIX = "params."
"""Only model parameters may be searched."""

PRUNER_STARTUP_TRIALS = 5
"""Trials completed before the pruner may stop any trial."""

PRUNER_WARMUP_FOLDS = 1
"""Folds a trial always runs before it can be pruned."""


@dataclass(frozen=True)
class TuneResult:
    """Outcome of a study.

    Attributes:
        best_value: Best ``cb_mae_main``.
        best_overrides: Experiment overrides merged with the best parameters.
        n_trials: Trials in the study (all states).
        folder: Tuning folder.
    """

    best_value: float
    best_overrides: dict[str, Any]
    n_trials: int
    folder: Path


def _nested(path: str, value: Any) -> dict[str, Any]:
    """Turn a dotted path and a value into a nested mapping.

    Args:
        path: E.g. ``"params.features.ewm_alpha"``.
        value: Value at the leaf.

    Returns:
        E.g. ``{"params": {"features": {"ewm_alpha": value}}}``.
    """
    result: Any = value
    for key in reversed(path.split(".")):
        result = {key: result}
    return result


def _deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    """Merge two nested mappings (``update`` wins), without the strict-key check.

    Args:
        base: First mapping.
        update: Second mapping.

    Returns:
        A new merged mapping.
    """
    merged = dict(base)
    for key, value in update.items():
        if isinstance(merged.get(key), Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def check_search_space(search: Mapping[str, Mapping[str, Any]]) -> None:
    """Validate a search space before any trial runs.

    Args:
        search: Dotted path → distribution.

    Raises:
        ValueError: If it is empty, a path is not under ``params.``, or a distribution is invalid.
    """
    if not search:
        raise ValueError("the experiment has no 'search' section: nothing to tune")
    for path, spec in search.items():
        if not path.startswith(PARAMS_PREFIX):
            raise ValueError(f"search path {path!r} must start with {PARAMS_PREFIX!r}")
        kind = spec.get("type")
        if kind in ("float", "int"):
            if "low" not in spec or "high" not in spec or spec["low"] >= spec["high"]:
                raise ValueError(f"search {path!r}: needs low < high")
        elif kind == "categorical":
            if not spec.get("choices"):
                raise ValueError(f"search {path!r}: needs a non-empty 'choices' list")
        else:
            raise ValueError(f"search {path!r}: type must be float, int or categorical")


def suggest(trial: optuna.Trial, search: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Sample one configuration of the search space.

    Args:
        trial: Optuna trial.
        search: Validated search space.

    Returns:
        Nested overrides, e.g. ``{"params": {"learning_rate": 0.03}}``.
    """
    overrides: dict[str, Any] = {}
    for path, spec in search.items():
        kind = spec["type"]
        if kind == "float":
            value = trial.suggest_float(
                path, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False))
            )
        elif kind == "int":
            value = trial.suggest_int(
                path, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log", False))
            )
        else:
            value = trial.suggest_categorical(path, list(spec["choices"]))
        overrides = _deep_merge(overrides, _nested(path, value))
    return overrides


def _main_cb_mae(oof: pd.DataFrame, groups: Mapping[str, str]) -> float:
    """Climate-balanced MAE on the main subset of the folds done so far.

    Args:
        oof: Accumulated OOF rows (with ``flagged``).
        groups: Station → climate group.

    Returns:
        The metric, or +inf when no main-subset day is scored yet.
    """
    main = main_rows(oof)
    if main is None or not main[TRUE_COLUMN].notna().any():
        return float("inf")
    return float(summarise(main, groups)["climate_balanced_mae"])


def cross_validate(
    model: ModelConfig,
    prepared: PreparedData,
    folds: Folds,
    view: str,
    groups: Mapping[str, str],
    seed: int,
    report: Callable[[int, float], None] | None = None,
) -> float:
    """In-memory CV of one configuration (no run folder): the trial objective.

    Each fold's bundles are built when the fold runs (:func:`~leafwet.training.runner.fold_bundles`,
    same masks as ``lw train``) and released afterwards, so a study never holds every fold.

    Args:
        model: Model configuration.
        prepared: Prepared training data.
        folds: Common folds.
        view: Validation view.
        groups: Station → climate group.
        seed: Seed of every fold.
        report: Called after each fold with ``(fold, metric so far)``; may raise to prune.

    Returns:
        ``cb_mae_main`` over every fold.
    """
    model_class = get_model_class(model.name)
    parts: list[pd.DataFrame] = []
    value = float("inf")
    for fold in range(folds.n_folds):
        train_fit, valid_fit, valid, _ = fold_bundles(prepared, folds, fold, view)
        seed_everything(seed)
        instance = model_class(model.params, model.flags, seed)
        instance.fit(train_fit, valid_fit, work_dir=None)
        predictions = check_predictions(
            instance.predict(strip_targets(valid)), len(valid.daily), model.name
        )
        parts.append(
            pd.DataFrame(
                {
                    STATION_COLUMN: valid.daily[STATION_COLUMN].to_numpy(),
                    DATE_COLUMN: valid.daily[DATE_COLUMN].to_numpy(),
                    TRUE_COLUMN: valid.daily[DAILY_TARGET].to_numpy(dtype=float),
                    PRED_COLUMN: predictions,
                    FLAGGED_COLUMN: flagged_column(valid.daily, prepared.flagged).to_numpy(),
                }
            )
        )
        value = _main_cb_mae(pd.concat(parts, ignore_index=True), groups)
        if report is not None:
            report(fold, value)
    return value


def _model_config(base: ModelConfig, overrides: Mapping[str, Any]) -> ModelConfig:
    """Apply nested overrides to a model configuration (only existing keys may change).

    Args:
        base: Model configuration.
        overrides: Nested overrides.

    Returns:
        The new configuration.
    """
    return from_dict(ModelConfig, merge_strict(config_to_dict(base), overrides))


def tune_experiment(
    experiment: ExperimentConfig,
    model: ModelConfig,
    prepared: PreparedData,
    folds: Folds,
    groups: Mapping[str, str],
    runs_root: str | Path = RUNS_ROOT,
    trials: int | None = None,
    timeout_minutes: float | None = None,
) -> TuneResult:
    """Run (or resume) the Optuna study of an experiment.

    Args:
        experiment: Experiment with ``search`` and ``tune``.
        model: Model configuration with the experiment overrides already applied.
        prepared: Prepared training data (once per study).
        folds: Common folds.
        groups: Station → climate group.
        runs_root: Root of the run folders.
        trials: Total trials (overrides ``experiment.tune.trials``).
        timeout_minutes: Time limit (overrides ``experiment.tune.timeout_minutes``; 0 = none).

    Returns:
        The best value and overrides.

    Raises:
        ValueError: If the search space is invalid or a sampled value does not exist in the
            model configuration.
    """
    check_search_space(experiment.search)
    get_model_class(model.name)
    options = experiment.tune
    total = options.trials if trials is None else trials
    limit = options.timeout_minutes if timeout_minutes is None else timeout_minutes
    folder = resolve_repo_path(Path(runs_root) / experiment.name / TUNING_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    seed = experiment.seeds[0]
    pruner = (
        optuna.pruners.MedianPruner(
            n_startup_trials=PRUNER_STARTUP_TRIALS, n_warmup_steps=PRUNER_WARMUP_FOLDS
        )
        if options.prune
        else optuna.pruners.NopPruner()
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=experiment.name,
        storage=f"sqlite:///{folder / STUDY_FILE}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=options.seed),
        pruner=pruner,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        """Cross-validate one sampled configuration.

        Args:
            trial: Optuna trial.

        Returns:
            ``cb_mae_main`` of the configuration.
        """
        config = _model_config(model, suggest(trial, experiment.search))

        def report(fold: int, value: float) -> None:
            trial.report(value, fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        started = time.perf_counter()
        value = cross_validate(config, prepared, folds, experiment.view, groups, seed, report)
        logger.info(
            "trial %d: cb_mae_main %.4f in %.0f s %s",
            trial.number,
            value,
            time.perf_counter() - started,
            trial.params,
        )
        return value

    done = sum(t.state.is_finished() for t in study.trials)
    remaining = max(total - done, 0)
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=limit * 60 if limit else None)
    study.trials_dataframe().to_csv(folder / TRIALS_FILE, index=False)
    best_overrides = _deep_merge(experiment.overrides, suggest_fixed(study.best_params))
    best = {
        "experiment": experiment.name,
        "metric": "cb_mae_main",
        "best_value": float(study.best_value),
        "best_trial": int(study.best_trial.number),
        "n_trials": len(study.trials),
        "best_params": dict(study.best_params),
        "overrides": best_overrides,
    }
    atomic_write_text(folder / BEST_FILE, yaml.safe_dump(best, sort_keys=False))
    return TuneResult(float(study.best_value), best_overrides, len(study.trials), folder)


def suggest_fixed(params: Mapping[str, Any]) -> dict[str, Any]:
    """Nested overrides from flat dotted parameters (e.g. Optuna's ``best_params``).

    Args:
        params: Dotted path → value.

    Returns:
        Nested overrides.
    """
    overrides: dict[str, Any] = {}
    for path, value in params.items():
        plain = value.item() if isinstance(value, np.generic) else value
        overrides = _deep_merge(overrides, _nested(path, plain))
    return overrides
