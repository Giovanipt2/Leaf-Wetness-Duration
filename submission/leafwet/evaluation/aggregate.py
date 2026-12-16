"""Compare runs (``lw aggregate``): the leaderboard of the internal competition.

Reads every ``runs/<experiment>/<model>/seed_<k>/meta.json`` and its ``eval/metrics.json``,
averages completed runs over seeds per experiment, model and view, and ranks them by the
ranking metric ``cb_mae_main`` (climate-balanced MAE on clean days ≥ 2019, DEC-040), with the
same metric on clean days and on all days next to it. Runs without the main metric (written
before the common data contract) are listed last and raise a warning. The folds fingerprint
and data-config hash are shown, and a warning is raised when the table mixes several versions,
which would make the comparison unfair (DEC-016).
Cost columns (DEC-029) come from the ``"cost"`` summary of ``meta.json``; times are only
comparable on one machine, so mixed machines also raise a warning.
"""

import os
from pathlib import Path

import pandas as pd

from leafwet.evaluation.cost import (
    COST_FIELDS,
    FIT_TIME,
    FLOPS_PER_SAMPLE,
    MODEL_SIZE,
    N_PARAMETERS,
    PREDICT_MS_PER_1K,
)
from leafwet.evaluation.evaluate import METRICS_FILE
from leafwet.evaluation.metrics import MAIN_METRIC
from leafwet.registry.run import EVAL_DIR, META_FILE, RUNS_ROOT, SEED_PREFIX, RunStatus
from leafwet.utils.io import read_json
from leafwet.utils.paths import resolve_repo_path

METRIC_COLUMNS = (
    MAIN_METRIC,
    "mae_main",
    "bias_main",
    "outside_mae_main",
    "cb_mae_clean",
    "climate_balanced_mae",
    "mae",
    "bias",
    "outside_mae",
)
"""Metrics copied from ``eval/metrics.json`` into the run table."""

GROUP_COLUMNS = ["experiment", "model", "view", "folds_fingerprint", "data_config_hash"]
"""Columns identifying a comparable configuration."""

VERSION_COLUMNS = ("folds_fingerprint", "data_config_hash")
"""Columns that must be unique for runs to be comparable."""

MACHINE_COLUMN = "machine"
"""Host and accelerator of a run (``hostname / cuda device``, ``mps`` or ``cpu``)."""

CPU_LABEL = "cpu"
"""Accelerator label of runs without CUDA or MPS (every GBDT run)."""

MPS_LABEL = "mps"
"""Accelerator label of network runs on Apple silicon."""

ALL_DAYS_METRIC = "climate_balanced_mae"
"""Climate-balanced MAE on all days (tie-breaker, and the only metric of older runs)."""


def collect_runs(
    runs_root: str | os.PathLike[str] = RUNS_ROOT, experiment_prefix: str | None = None
) -> pd.DataFrame:
    """One row per run folder.

    Args:
        runs_root: Root of the run folders; a relative path is anchored at the repository root.
        experiment_prefix: Keep only experiments whose name starts with this prefix.

    Returns:
        Run table (empty if no run matches).
    """
    root = resolve_repo_path(runs_root)
    rows = []
    for meta_path in sorted(Path(root).glob(f"*/*/{SEED_PREFIX}*/{META_FILE}")):
        meta = read_json(meta_path)
        if experiment_prefix and not str(meta.get("experiment", "")).startswith(experiment_prefix):
            continue
        metrics_path = meta_path.parent / EVAL_DIR / METRICS_FILE
        metrics = read_json(metrics_path) if metrics_path.is_file() else {}
        cost = meta.get("cost") or {}
        machine = meta.get("machine") or {}
        accelerator = machine.get("cuda_device") or (
            MPS_LABEL if machine.get("mps_available") else CPU_LABEL
        )
        machine_label = f"{machine.get('hostname')} / {accelerator}"
        rows.append(
            {
                "experiment": meta.get("experiment"),
                "model": meta.get("model"),
                "seed": meta.get("seed"),
                "view": meta.get("view"),
                "status": meta.get("status"),
                **{name: metrics.get(name) for name in METRIC_COLUMNS},
                "fit_time_s": meta.get("fit_time_s"),
                **{name: cost.get(name) for name in COST_FIELDS if name != FIT_TIME},
                MACHINE_COLUMN: machine_label,
                "folds_fingerprint": meta.get("folds_fingerprint"),
                "data_config_hash": meta.get("data_config_hash"),
                "run_hash": meta.get("run_hash"),
                "path": str(meta_path.parent),
            }
        )
    table = pd.DataFrame(rows)
    numeric = [c for c in (*METRIC_COLUMNS, *COST_FIELDS) if c in table]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")
    return table


def leaderboard(runs: pd.DataFrame) -> pd.DataFrame:
    """Average completed runs over seeds and rank them.

    Args:
        runs: Table from :func:`collect_runs`.

    Returns:
        One row per configuration with ``n_seeds``; mean and standard deviation of the ranking
        metric ``cb_mae_main``; mean MAE, bias and outside MAE on the main subset; mean
        climate-balanced MAE on clean days and on all days; and the mean cost columns (fit time,
        inference time per 1,000 rows, parameters, FLOPs per sample, model size). Best first;
        runs without the main metric last.
    """
    if runs.empty:
        return runs
    done = runs[runs["status"] == RunStatus.COMPLETED]
    if done.empty:
        return done
    table = (
        done.groupby(GROUP_COLUMNS, dropna=False)
        .agg(
            n_seeds=("seed", "nunique"),
            cb_mae_main=(MAIN_METRIC, "mean"),
            cb_mae_main_std=(MAIN_METRIC, "std"),
            mae_main=("mae_main", "mean"),
            bias_main=("bias_main", "mean"),
            outside_mae_main=("outside_mae_main", "mean"),
            cb_mae_clean=("cb_mae_clean", "mean"),
            cb_mae_all=(ALL_DAYS_METRIC, "mean"),
            fit_time_s=(FIT_TIME, "mean"),
            predict_ms_per_1k_rows=(PREDICT_MS_PER_1K, "mean"),
            n_parameters=(N_PARAMETERS, "mean"),
            flops_per_sample=(FLOPS_PER_SAMPLE, "mean"),
            model_size_bytes=(MODEL_SIZE, "mean"),
        )
        .reset_index()
    )
    return table.sort_values(["cb_mae_main", "cb_mae_all"], na_position="last", ignore_index=True)


def version_warnings(runs: pd.DataFrame) -> list[str]:
    """Warn when completed runs use different folds, data configurations or machines.

    Args:
        runs: Table from :func:`collect_runs`.

    Returns:
        Human-readable warnings (empty when everything is comparable).
    """
    if runs.empty:
        return []
    done = runs[runs["status"] == RunStatus.COMPLETED]
    warnings = []
    for column in VERSION_COLUMNS:
        values = sorted(done[column].dropna().unique())
        if len(values) > 1:
            warnings.append(
                f"runs use {len(values)} different {column} values {values}: compare only rows "
                "with the same value, or re-run the older ones"
            )
    without_main = done[done[MAIN_METRIC].isna()]
    if not without_main.empty:
        names = sorted(without_main["experiment"].dropna().unique())
        warnings.append(
            f"{len(without_main)} completed runs have no main metric ({MAIN_METRIC}) {names}: "
            "they predate the common data contract (DEC-052); re-run them to compare"
        )
    machines = sorted(done[MACHINE_COLUMN].dropna().unique())
    if len(machines) > 1:
        warnings.append(
            f"runs come from {len(machines)} machines {machines}: errors are comparable, times "
            "are not (re-run the finalists on one machine for the cost analysis)"
        )
    return warnings
