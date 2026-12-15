"""Per-fold cross-validation runner behind ``lw train``.

For each seed of an experiment the runner decides start / skip / resume / conflict
(:mod:`leafwet.registry.run`). The guarded bundle is prepared once per run with the model's data
options (common contract, DEC-052, :mod:`leafwet.data.prepare`): sensor flags, input cleaning,
regime. Then for each common fold it seeds every generator, splits the prepared bundle
(:func:`~leafwet.data.splits.split_bundle`), hides the training targets of flagged and
regime-excluded days, keeps the validation targets only on the main subset (clean days ≥ 2019,
used for early stopping, DEC-025), fits, predicts the validation days from a bundle without
targets, clips predictions to [0, 24] and writes ``oof/fold_<k>.parquet`` with the unmasked
truth and the ``flagged`` column. A fold whose file exists is not recomputed, so an interrupted run
resumes at the first missing fold (networks also resume inside the fold from their
checkpoints). Each fold also records its cost (fit and predict times, model size, parameters,
FLOPs: :mod:`leafwet.evaluation.cost`, DEC-029). When every fold is done, the predictions are
merged and evaluated (``eval/``), and ``meta.json`` receives the total fit time, the run cost
summary (``"cost"``) and the median of every ``best_*`` value across folds (used to train the
final model, DEC-025).
"""

import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from leafwet.config import DataConfig, ExperimentConfig, ModelConfig, config_hash
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DAILY_TARGET, DATE_COLUMN, FLAGGED_COLUMN, STATION_COLUMN
from leafwet.data.prepare import (
    PreparedData,
    check_options,
    days_in,
    flagged_column,
    main_subset,
    mask_targets,
    prepare_training,
    strip_targets,
)
from leafwet.data.splits import Folds, split_bundle, subsample_training_stations
from leafwet.evaluation.cost import FIT_TIME, fold_cost, summarise_cost
from leafwet.evaluation.evaluate import evaluate_run, oof_path
from leafwet.evaluation.metrics import MAIN_METRIC, PRED_COLUMN, TRUE_COLUMN, mae
from leafwet.models.registry import get_model_class
from leafwet.registry.run import (
    RUNS_ROOT,
    RunAction,
    RunPaths,
    RunSpec,
    begin_run,
    complete_run,
    describe_action,
    fail_run,
    read_history,
    write_history,
)
from leafwet.utils.io import atomic_path
from leafwet.utils.log import get_logger, setup_logging
from leafwet.utils.seeding import seed_everything

logger = get_logger(__name__)

MIN_DH = 0.0
"""Smallest possible daily wetness duration (hours)."""

MAX_DH = 24.0
"""Largest possible daily wetness duration (hours)."""

FOLD_COLUMN = "fold"
"""Fold index column of the OOF files and of the history."""

FOLD_FILE = "fold_{fold}.parquet"
"""Name template of the per-fold OOF files."""

FOLD_WORK_DIR = "fold_{fold}"
"""Name template of the per-fold checkpoint folder."""

BEST_PREFIX = "best_"
"""Prefix of the ``fit_info`` values whose median across folds is recorded."""


@dataclass(frozen=True)
class RunOutcome:
    """Result of one seed of an experiment.

    Attributes:
        paths: Run folder.
        action: What was done (start, skip, resume, or the dry-run decision).
        metrics: Headline metrics when the run was trained now; None otherwise.
    """

    paths: RunPaths
    action: RunAction
    metrics: dict[str, Any] | None


def _fold_file(paths: RunPaths, fold: int) -> Any:
    """Path of a fold's OOF file.

    Args:
        paths: Run folder.
        fold: Fold index.

    Returns:
        ``<run>/oof/fold_<k>.parquet``.
    """
    return paths.oof / FOLD_FILE.format(fold=fold)


def check_predictions(predictions: np.ndarray, expected_rows: int, model: str) -> np.ndarray:
    """Validate and clip predictions.

    Args:
        predictions: Raw model output.
        expected_rows: Number of rows of the predicted daily frame.
        model: Model name, for error messages.

    Returns:
        Predictions clipped to [0, 24].

    Raises:
        ValueError: If the length is wrong or a prediction is NaN.
    """
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != expected_rows:
        raise ValueError(f"{model}: {len(values)} predictions for {expected_rows} rows")
    if np.isnan(values).any():
        raise ValueError(f"{model}: {int(np.isnan(values).sum())} NaN predictions")
    return np.clip(values, MIN_DH, MAX_DH)


def fold_bundles(
    prepared: PreparedData,
    folds: Folds,
    fold: int,
    view: str,
    train_station_fraction: float = 1.0,
) -> tuple[DataBundle, DataBundle, DataBundle, np.ndarray]:
    """Bundles of one fold under the common contract.

    Args:
        prepared: Prepared training data of the run.
        folds: Common folds.
        fold: Fold index.
        view: Validation view.
        train_station_fraction: Share of the fold's training stations to keep (reduced-station
            experiment); the validation stations are never reduced.

    Returns:
        ``(train_fit, valid_fit, valid_truth, valid_main)``: training bundle with hidden targets,
        validation bundle for early stopping (targets on the main subset only), validation bundle
        with the unmasked truth, and the main-subset mask of its rows.

    Raises:
        ValueError: If the fold has no validation day, or no known target on its main subset.
    """
    train, valid = split_bundle(prepared.bundle, folds, fold, view)
    if valid.daily.empty:
        raise ValueError(f"fold {fold} has no validation day in view '{view}'")
    if train_station_fraction != 1.0:
        train = train.filter(
            stations=subsample_training_stations(folds, fold, train_station_fraction)
        )
    train_fit = mask_targets(train, days_in(train.daily, prepared.hidden))
    valid_main = main_subset(valid.daily, prepared.flagged)
    valid_fit = mask_targets(valid, ~valid_main)
    if not valid_fit.daily[DAILY_TARGET].notna().any():
        raise ValueError(f"fold {fold} has no known target on its main subset (clean days ≥ 2019)")
    return train_fit, valid_fit, valid, valid_main


def _run_fold(
    spec: RunSpec, paths: RunPaths, prepared: PreparedData, folds: Folds, fold: int
) -> dict[str, Any]:
    """Train and predict one fold, writing its OOF file.

    Args:
        spec: Run.
        paths: Run folder.
        prepared: Prepared training data (all training stations).
        folds: Common folds.
        fold: Fold index.

    Returns:
        History row of the fold.

    Raises:
        ValueError: If the fold has no usable validation day or the predictions are invalid.
    """
    seed_everything(spec.seed)
    train_fit, valid_fit, valid, valid_main = fold_bundles(
        prepared, folds, fold, spec.view, spec.train_station_fraction
    )
    model_class = get_model_class(spec.model.name)
    model = model_class(spec.model.params, spec.model.flags, spec.seed)
    started = time.perf_counter()
    model.fit(train_fit, valid_fit, work_dir=paths.checkpoints / FOLD_WORK_DIR.format(fold=fold))
    fit_time = time.perf_counter() - started
    started = time.perf_counter()
    raw_predictions = model.predict(strip_targets(valid))
    predict_time = time.perf_counter() - started
    predictions = check_predictions(raw_predictions, len(valid.daily), spec.model.name)
    oof = pd.DataFrame(
        {
            STATION_COLUMN: valid.daily[STATION_COLUMN].to_numpy(),
            DATE_COLUMN: valid.daily[DATE_COLUMN].to_numpy(),
            TRUE_COLUMN: valid.daily[DAILY_TARGET].to_numpy(dtype=float),
            PRED_COLUMN: predictions,
            FOLD_COLUMN: fold,
            FLAGGED_COLUMN: flagged_column(valid.daily, prepared.flagged).to_numpy(),
        }
    )
    with atomic_path(_fold_file(paths, fold)) as tmp_path:
        oof.to_parquet(tmp_path, index=False)
    scored = valid_main & oof[TRUE_COLUMN].notna().to_numpy()
    row = {
        FOLD_COLUMN: fold,
        "n_train_days": len(train_fit.daily),
        "n_train_targets": int(train_fit.daily[DAILY_TARGET].notna().sum()),
        "n_valid_days": len(valid.daily),
        "valid_mae": mae(oof[TRUE_COLUMN].to_numpy()[scored], oof[PRED_COLUMN].to_numpy()[scored]),
        **fold_cost(model, fit_time, predict_time, len(valid.daily)),
        **model.fit_info(),
    }
    logger.info("fold %d: valid MAE (main subset) %.4f in %.1f s", fold, row["valid_mae"], fit_time)
    return row


def _median_best_values(history: list[dict[str, Any]]) -> dict[str, float]:
    """Median across folds of every ``best_*`` value (e.g. ``best_iteration``).

    Args:
        history: Fold rows (values may be strings when read back from CSV).

    Returns:
        ``{"median_best_iteration": ...}``-style dictionary.
    """
    keys = {key for row in history for key in row if str(key).startswith(BEST_PREFIX)}
    medians = {}
    for key in sorted(keys):
        values = [float(row[key]) for row in history if row.get(key) not in (None, "")]
        if values:
            medians[f"median_{key}"] = float(statistics.median(values))
    return medians


def _train_run(
    spec: RunSpec,
    paths: RunPaths,
    prepared: PreparedData,
    folds: Folds,
    groups: Mapping[str, str],
) -> dict[str, Any]:
    """Run every missing fold, then merge, evaluate and complete the run.

    Args:
        spec: Run.
        paths: Run folder (already begun).
        prepared: Prepared training data.
        folds: Common folds.
        groups: Station → climate group.

    Returns:
        Headline metrics.
    """
    history: list[dict[str, Any]] = list(read_history(paths))
    for fold in range(folds.n_folds):
        if _fold_file(paths, fold).is_file():
            logger.info("fold %d already done: kept", fold)
            continue
        row = _run_fold(spec, paths, prepared, folds, fold)
        history = [r for r in history if int(r[FOLD_COLUMN]) != fold] + [row]
        history.sort(key=lambda r: int(r[FOLD_COLUMN]))
        write_history(paths, history)
    merged = pd.concat(
        [pd.read_parquet(_fold_file(paths, fold)) for fold in range(folds.n_folds)],
        ignore_index=True,
    )
    with atomic_path(oof_path(paths)) as tmp_path:
        merged.to_parquet(tmp_path, index=False)
    metrics = evaluate_run(paths, groups)
    cost = summarise_cost(history)
    complete_run(paths, cost[FIT_TIME] or 0.0, extra={"cost": cost, **_median_best_values(history)})
    return metrics


def train_experiment(
    experiment: ExperimentConfig,
    model: ModelConfig,
    data_config: DataConfig,
    folds: Folds,
    groups: Mapping[str, str],
    load_bundle: Callable[[], DataBundle],
    runs_root: str = str(RUNS_ROOT),
    dry_run: bool = False,
) -> list[RunOutcome]:
    """Train every seed of an experiment on the common folds.

    Args:
        experiment: Experiment configuration (seeds, view).
        model: Model configuration, overrides already applied (its ``data`` options select the
            regime and the flag handling).
        data_config: Data configuration (cleaning limits, flag thresholds); its hash is part of
            the run identity.
        folds: Common folds.
        groups: Station → climate group.
        load_bundle: Returns the guarded training bundle (called once, only if needed).
        runs_root: Root of the run folders.
        dry_run: Only report what would be done.

    Returns:
        One outcome per seed.

    Raises:
        RunConflictError: If a run folder holds another configuration (not in dry run).
        ValueError: If the model's data options are invalid.
        Exception: Any training error, after the run is marked as failed.
    """
    get_model_class(model.name)  # Fail fast on an unknown model.
    check_options(model.data)
    data_config_hash = config_hash(data_config)
    outcomes: list[RunOutcome] = []
    prepared: PreparedData | None = None
    for seed in experiment.seeds:
        spec = RunSpec(
            experiment=experiment.name,
            model=model,
            seed=seed,
            view=experiment.view,
            train_station_fraction=experiment.train_station_fraction,
            data_config_hash=data_config_hash,
            folds_fingerprint=folds.fingerprint,
        )
        paths = RunPaths.for_spec(spec, runs_root)
        action = begin_run(paths, spec, dry_run=dry_run)
        print(describe_action(action, paths, spec))
        if dry_run or action == RunAction.SKIP:
            outcomes.append(RunOutcome(paths, action, None))
            continue
        if prepared is None:
            prepared = prepare_training(load_bundle(), data_config, model.data)
        setup_logging(log_file=paths.log)
        try:
            metrics = _train_run(spec, paths, prepared, folds, groups)
        except Exception as error:
            fail_run(paths, f"{type(error).__name__}: {error}")
            raise
        finally:
            setup_logging()
        logger.info("%s: %s %s", paths.root, MAIN_METRIC, metrics[MAIN_METRIC])
        outcomes.append(RunOutcome(paths, action, metrics))
    return outcomes
