"""Compare runs (``lw aggregate``): the leaderboard of the internal competition.

Reads every ``runs/<experiment>/<model>/seed_<k>/meta.json`` and its ``eval/metrics.json``,
averages completed runs over seeds per experiment, model and view, and ranks them by the
climate-balanced MAE. The folds fingerprint and data-config hash are shown, and a warning is
raised when the table mixes several versions, which would make the comparison unfair (DEC-016).
"""

import os
from pathlib import Path

import pandas as pd

from leafwet.evaluation.evaluate import METRICS_FILE
from leafwet.registry.run import EVAL_DIR, META_FILE, RUNS_ROOT, SEED_PREFIX, RunStatus
from leafwet.utils.io import read_json
from leafwet.utils.paths import resolve_repo_path

METRIC_COLUMNS = ("climate_balanced_mae", "mae", "bias", "outside_mae")
"""Metrics copied from ``eval/metrics.json`` into the run table."""

GROUP_COLUMNS = ["experiment", "model", "view", "folds_fingerprint", "data_config_hash"]
"""Columns identifying a comparable configuration."""

VERSION_COLUMNS = ("folds_fingerprint", "data_config_hash")
"""Columns that must be unique for runs to be comparable."""

PRIMARY_METRIC = "climate_balanced_mae"
"""Ranking metric."""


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
        rows.append(
            {
                "experiment": meta.get("experiment"),
                "model": meta.get("model"),
                "seed": meta.get("seed"),
                "view": meta.get("view"),
                "status": meta.get("status"),
                **{name: metrics.get(name) for name in METRIC_COLUMNS},
                "fit_time_s": meta.get("fit_time_s"),
                "folds_fingerprint": meta.get("folds_fingerprint"),
                "data_config_hash": meta.get("data_config_hash"),
                "run_hash": meta.get("run_hash"),
                "path": str(meta_path.parent),
            }
        )
    return pd.DataFrame(rows)


def leaderboard(runs: pd.DataFrame) -> pd.DataFrame:
    """Average completed runs over seeds and rank them.

    Args:
        runs: Table from :func:`collect_runs`.

    Returns:
        One row per configuration with ``n_seeds``, mean and standard deviation of the
        climate-balanced MAE, mean plain MAE, bias, outside MAE and fit time; best first.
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
            cb_mae=(PRIMARY_METRIC, "mean"),
            cb_mae_std=(PRIMARY_METRIC, "std"),
            mae=("mae", "mean"),
            bias=("bias", "mean"),
            outside_mae=("outside_mae", "mean"),
            fit_time_s=("fit_time_s", "mean"),
        )
        .reset_index()
    )
    return table.sort_values("cb_mae", ignore_index=True)


def version_warnings(runs: pd.DataFrame) -> list[str]:
    """Warn when completed runs use different folds or data configurations.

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
    return warnings
