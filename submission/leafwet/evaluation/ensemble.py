"""Ensembles for the MAE (``lw ensemble``, phase B, DEC-060).

Members are configurations (each one the mean of its seeds, :func:`~leafwet.evaluation.compare.
load_oof`). The ensemble prediction is ``Σ w_m · prediction_m`` with ``w_m ≥ 0`` and
``Σ w_m = 1``. The weights minimise the **climate-balanced MAE on the main subset** (clean days
≥ 2019): with the row weights of :func:`row_weights` the weighted MAE equals the ranking metric,
and minimising a weighted absolute error over the simplex is a **linear program**, solved
exactly (HiGHS through ``scipy.optimize.linprog``).

No optimism: the weights applied to the days of fold ``k`` are learned on the other folds only
(:func:`nested_weights`), which gives an honest ensemble OOF; the weights used on the test
predictions are learned on every fold.
"""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from leafwet.data.climate import TEST_CLIMATE_GROUPS
from leafwet.data.constants import DATE_COLUMN, FLAGGED_COLUMN, MAIN_METRIC_MIN_YEAR, STATION_COLUMN
from leafwet.evaluation.evaluate import OOF_FILE, evaluate_run
from leafwet.evaluation.metrics import PRED_COLUMN, TRUE_COLUMN
from leafwet.registry.run import RUNS_ROOT, SEED_PREFIX, RunPaths, RunStatus
from leafwet.utils.io import atomic_path, atomic_write_json
from leafwet.utils.paths import resolve_repo_path

FOLD_COLUMN = "fold"
"""Fold of each OOF row."""

KEYS = [STATION_COLUMN, DATE_COLUMN]
"""Columns identifying a station-day."""


@dataclass(frozen=True)
class EnsembleResult:
    """Outcome of :func:`nested_weights`.

    Attributes:
        oof: Honest ensemble OOF (station, date, truth, prediction, fold, flagged).
        fold_weights: Weights used on each fold (learned on the other folds), fold → weights.
        final_weights: Weights learned on every fold (used on the test predictions).
        members: Member names, in the order of the weights.
    """

    oof: pd.DataFrame
    fold_weights: dict[int, list[float]]
    final_weights: list[float]
    members: list[str]


def align_members(oofs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Put the members' OOF predictions side by side on their common days.

    Args:
        oofs: Member name → OOF frame (``station_id``, ``date``, ``dh_true``, ``dh_pred``,
            ``fold``, ``flagged``).

    Returns:
        One row per common station-day: keys, truth, fold, flagged and one ``pred_<member>``
        column per member.

    Raises:
        ValueError: If fewer than one member is given or a member has no ``flagged`` column.
    """
    if not oofs:
        raise ValueError("an ensemble needs at least one member")
    frame = None
    for name, oof in oofs.items():
        if FLAGGED_COLUMN not in oof:
            raise ValueError(f"member {name} has no 'flagged' column (re-run it, DEC-052)")
        part = oof[[*KEYS, PRED_COLUMN]].rename(columns={PRED_COLUMN: f"pred_{name}"})
        if frame is None:
            base = oof[[*KEYS, TRUE_COLUMN, FOLD_COLUMN, FLAGGED_COLUMN]]
            frame = base.merge(part, on=KEYS)
        else:
            frame = frame.merge(part, on=KEYS)
    return frame.reset_index(drop=True)


def row_weights(frame: pd.DataFrame, groups: Mapping[str, str]) -> np.ndarray:
    """Weights making the weighted MAE equal to the climate-balanced MAE of the main subset.

    Args:
        frame: Rows with ``station_id``, ``date``, ``dh_true`` and ``flagged``.
        groups: Station → climate group.

    Returns:
        One weight per row: 0 outside the main subset (flagged, before 2019, unknown truth) or
        outside the test climate types; otherwise 1 / (types × stations of the type × days of
        the station), so that every test type weighs the same.
    """
    year = pd.to_datetime(frame[DATE_COLUMN]).dt.year
    group = frame[STATION_COLUMN].map(groups)
    main = (
        ~frame[FLAGGED_COLUMN].astype(bool)
        & (year >= MAIN_METRIC_MIN_YEAR)
        & frame[TRUE_COLUMN].notna()
        & group.isin(TEST_CLIMATE_GROUPS)
    )
    weights = np.zeros(len(frame))
    if not main.any():
        return weights
    stations = frame.loc[main, STATION_COLUMN]
    days = stations.map(stations.value_counts())
    per_type = stations.groupby(group[main]).transform("nunique")
    n_types = group[main].nunique()
    weights[main.to_numpy()] = 1.0 / (n_types * per_type.to_numpy() * days.to_numpy())
    return weights


def fit_simplex_weights(
    predictions: np.ndarray, truth: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Exact simplex weights minimising ``Σ_i weights_i · |predictions_i · a − truth_i|``.

    Linear program in ``(a, u, v)``: ``P a − u + v = y``, ``u, v ≥ 0``, ``a ≥ 0``,
    ``Σ a = 1``, minimise ``Σ weights (u + v)``. Rows of weight 0 are dropped first.

    Args:
        predictions: ``[n, m]`` member predictions.
        truth: ``[n]`` targets.
        weights: ``[n]`` row weights.

    Returns:
        ``[m]`` weights (non-negative, summing to 1).

    Raises:
        RuntimeError: If the solver fails.
    """
    keep = weights > 0
    p, y, w = predictions[keep], truth[keep], weights[keep]
    n, m = p.shape
    if m == 1:
        return np.ones(1)
    identity = sparse.identity(n, format="csr")
    a_eq = sparse.vstack(
        [
            sparse.hstack([sparse.csr_matrix(p), -identity, identity]),
            sparse.hstack([sparse.csr_matrix(np.ones((1, m))), sparse.csr_matrix((1, 2 * n))]),
        ]
    ).tocsr()
    b_eq = np.r_[y, 1.0]
    cost = np.r_[np.zeros(m), w, w]
    result = linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not result.success:
        raise RuntimeError(f"ensemble weights: solver failed ({result.message})")
    solution = np.clip(result.x[:m], 0, None)
    return solution / solution.sum()


def nested_weights(
    frame: pd.DataFrame, members: Sequence[str], groups: Mapping[str, str], method: str = "weights"
) -> EnsembleResult:
    """Honest ensemble OOF: fold ``k`` uses weights learned on the other folds.

    Args:
        frame: Output of :func:`align_members`.
        members: Member names (columns ``pred_<member>``).
        groups: Station → climate group.
        method: ``"weights"`` (optimal simplex weights) or ``"mean"`` (equal weights).

    Returns:
        The ensemble result.

    Raises:
        ValueError: If the method is unknown.
    """
    if method not in ("weights", "mean"):
        raise ValueError(f"method must be 'weights' or 'mean', got {method!r}")
    columns = [f"pred_{member}" for member in members]
    predictions = frame[columns].to_numpy(dtype=float)
    truth = frame[TRUE_COLUMN].to_numpy(dtype=float)
    folds = frame[FOLD_COLUMN].to_numpy()

    def fit(rows: np.ndarray) -> np.ndarray:
        if method == "mean":
            return np.full(len(members), 1.0 / len(members))
        part = frame[rows]
        return fit_simplex_weights(
            predictions[rows], np.nan_to_num(truth[rows]), row_weights(part, groups)
        )

    ensemble = np.empty(len(frame))
    fold_weights = {}
    for fold in sorted(np.unique(folds)):
        weights = fit(folds != fold)
        fold_weights[int(fold)] = [float(value) for value in weights]
        ensemble[folds == fold] = predictions[folds == fold] @ weights
    final = fit(np.ones(len(frame), dtype=bool))
    oof = frame[[*KEYS, TRUE_COLUMN, FOLD_COLUMN, FLAGGED_COLUMN]].assign(
        **{PRED_COLUMN: np.clip(ensemble, 0.0, 24.0)}
    )
    return EnsembleResult(oof, fold_weights, [float(value) for value in final], list(members))


ENSEMBLE_MODEL = "ensemble"
"""Model folder name of the virtual ensemble runs."""


def write_derived_run(
    oof: pd.DataFrame,
    name: str,
    model: str,
    groups: Mapping[str, str],
    reference_meta: Mapping[str, object],
    extra: Mapping[str, object],
    runs_root: str | os.PathLike[str] = RUNS_ROOT,
) -> RunPaths:
    """Store predictions derived from other runs (ensemble, post-processing) as a completed run.

    ``lw compare`` and ``lw aggregate`` then read it like any trained run.

    Args:
        oof: Honest OOF frame (with ``flagged``).
        name: Experiment name.
        model: Model folder name (``ensemble``, ``postprocess``).
        groups: Station → climate group.
        reference_meta: ``meta.json`` of a source run (folds fingerprint, data-config hash).
        extra: Extra fields of ``meta.json`` (members, weights, thresholds…).
        runs_root: Root of the run folders.

    Returns:
        The run folder ``runs/<name>/<model>/seed_0``.
    """
    paths = RunPaths(resolve_repo_path(Path(runs_root) / name / model / f"{SEED_PREFIX}0"))
    with atomic_path(paths.oof / OOF_FILE) as tmp_path:
        oof.to_parquet(tmp_path, index=False)
    meta = {
        "experiment": name,
        "model": model,
        "seed": 0,
        "view": reference_meta.get("view", "spatial"),
        "status": RunStatus.COMPLETED,
        "fit_time_s": 0.0,
        "folds_fingerprint": reference_meta.get("folds_fingerprint"),
        "data_config_hash": reference_meta.get("data_config_hash"),
        "run_hash": name,
        "machine": reference_meta.get("machine"),
        "cost": {},
        **extra,
    }
    atomic_write_json(paths.meta, meta)
    evaluate_run(paths, groups)
    return paths


def write_virtual_run(
    result: EnsembleResult,
    name: str,
    groups: Mapping[str, str],
    reference_meta: Mapping[str, object],
    runs_root: str | os.PathLike[str] = RUNS_ROOT,
) -> RunPaths:
    """Store an ensemble as a completed run (see :func:`write_derived_run`).

    Args:
        result: Ensemble result.
        name: Experiment name of the ensemble.
        groups: Station → climate group.
        reference_meta: ``meta.json`` of a member.
        runs_root: Root of the run folders.

    Returns:
        The run folder ``runs/<name>/ensemble/seed_0``.
    """
    extra = {
        "members": result.members,
        "final_weights": dict(zip(result.members, result.final_weights, strict=True)),
        "fold_weights": result.fold_weights,
    }
    return write_derived_run(
        result.oof, name, ENSEMBLE_MODEL, groups, reference_meta, extra, runs_root
    )


def combine_test_predictions(files: Sequence[Path], weights: Sequence[float]) -> pd.DataFrame:
    """Weighted mean of members' submission files (same ids, any order).

    Args:
        files: Validated ``id,dh`` files of the members.
        weights: Final ensemble weights, in the same order.

    Returns:
        ``id,dh`` frame in the order of the first file.

    Raises:
        ValueError: If the files do not share the same ids.
    """
    frames = [pd.read_csv(file, dtype={"id": str}).set_index("id")["dh"] for file in files]
    ids = frames[0].index
    for frame, file in zip(frames, files, strict=True):
        if len(frame) != len(ids) or not frame.index.isin(ids).all():
            raise ValueError(f"{file} does not have the same ids as {files[0]}")
    combined = sum(
        weight * frame.reindex(ids) for weight, frame in zip(weights, frames, strict=True)
    )
    return pd.DataFrame({"id": ids, "dh": np.clip(combined.to_numpy(), 0.0, 24.0)})
