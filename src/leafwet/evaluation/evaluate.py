"""Evaluate a run from its saved out-of-fold predictions (``lw evaluate``).

Metrics are always recomputed from ``oof/predictions.parquet`` by the pure functions of
:mod:`leafwet.evaluation.metrics`, never computed inside a model, so every number in the
report can be regenerated from saved predictions.

Outputs in ``<run>/eval/``: ``metrics.json`` (headline numbers: ranking metric on the main
subset, plus clean days and all days, :func:`~leafwet.evaluation.metrics.headline`),
``per_station.csv``, ``per_climate.csv`` and ``per_month.csv``. The tables use the main subset
(clean days ≥ 2019), or every day for older runs without the ``flagged`` column.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from leafwet.evaluation.metrics import (
    TRUE_COLUMN,
    headline,
    main_rows,
    per_climate,
    per_month,
    per_station,
)
from leafwet.registry.run import RunPaths
from leafwet.utils.io import atomic_write_json, atomic_write_text

OOF_FILE = "predictions.parquet"
"""All out-of-fold predictions of a run."""

METRICS_FILE = "metrics.json"
"""Headline metrics of a run."""

TABLE_FILES = {
    "per_station.csv": per_station,
    "per_climate.csv": per_climate,
}
"""Per-station and per-climate tables (functions taking the OOF frame and the groups)."""

PER_MONTH_FILE = "per_month.csv"
"""Per-month table."""

FLOAT_FORMAT = "%.4f"
"""Number format of the CSV tables."""


def oof_path(paths: RunPaths) -> Path:
    """Path of the merged out-of-fold predictions.

    Args:
        paths: Run folder.

    Returns:
        ``<run>/oof/predictions.parquet``.
    """
    return paths.oof / OOF_FILE


def evaluate_run(paths: RunPaths, groups: Mapping[str, str]) -> dict[str, Any]:
    """Compute and write the metrics of a run.

    Args:
        paths: Run folder containing ``oof/predictions.parquet``.
        groups: Station → climate group.

    Returns:
        The headline metrics (also written to ``eval/metrics.json``).

    Raises:
        FileNotFoundError: If the run has no merged OOF predictions.
    """
    frame = pd.read_parquet(oof_path(paths))
    summary = headline(frame, groups)
    atomic_write_json(paths.eval / METRICS_FILE, summary)
    main = main_rows(frame)
    tables = main if main is not None and main[TRUE_COLUMN].notna().any() else frame
    for file_name, table in TABLE_FILES.items():
        text = table(tables, groups).to_csv(index=False, float_format=FLOAT_FORMAT)
        atomic_write_text(paths.eval / file_name, text)
    text = per_month(tables).to_csv(index=False, float_format=FLOAT_FORMAT)
    atomic_write_text(paths.eval / PER_MONTH_FILE, text)
    return summary
