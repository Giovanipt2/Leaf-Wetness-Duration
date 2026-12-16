"""Cost contract: what every run records about its compute cost (DEC-029).

The teaching staff ask for a cost analysis (parameters, FLOPs, training and inference time) and
cost-benefit plots. Fitted fold models are not kept, so every cost figure is captured **during
training**, per fold, in ``history.csv``, and summarised in ``meta.json`` under ``"cost"``:

========================== ==================================================================
``fit_time_s``             wall time of ``fit`` (per fold; the run total is also top-level)
``predict_time_s``         wall time of ``predict`` on the validation fold
``predict_ms_per_1k_rows`` inference time per 1,000 station-days
``model_size_bytes``       size of the pickled fitted model
``n_parameters``           reported by the model (:meth:`BaseModel.cost_info`); None if unknown
``flops_per_sample``       reported by the model; None if unknown
========================== ==================================================================

Times are only comparable on the same machine: ``meta.json`` records it, and ``lw aggregate``
warns when a table mixes machines. :func:`pareto_front` marks the configurations that no other
one beats on both error and cost, for the cost-benefit plots of the report.
"""

import pickle
import statistics
from collections.abc import Mapping
from typing import Any

import pandas as pd

FIT_TIME = "fit_time_s"
"""Training wall time (seconds)."""

PREDICT_TIME = "predict_time_s"
"""Inference wall time on the validation fold (seconds)."""

PREDICT_MS_PER_1K = "predict_ms_per_1k_rows"
"""Inference time per 1,000 predicted station-days (milliseconds)."""

MODEL_SIZE = "model_size_bytes"
"""Size of the pickled fitted model (bytes)."""

N_PARAMETERS = "n_parameters"
"""Number of learned scalars, as reported by the model."""

FLOPS_PER_SAMPLE = "flops_per_sample"
"""Floating-point operations per predicted station-day, as reported by the model."""

MODEL_REPORTED = (N_PARAMETERS, FLOPS_PER_SAMPLE)
"""Cost fields that only the model can report (``BaseModel.cost_info``)."""

COST_FIELDS = (FIT_TIME, PREDICT_TIME, PREDICT_MS_PER_1K, MODEL_SIZE, *MODEL_REPORTED)
"""Every per-fold cost column of ``history.csv``."""

SUMMED_FIELDS = (FIT_TIME, PREDICT_TIME)
"""Fields summed over folds in the run summary (the others use the median)."""

ROWS_PER_UNIT = 1000
"""Number of rows of the normalised inference time."""

MS_PER_S = 1000.0
"""Milliseconds in one second."""

DIGITS = 6
"""Rounding of the recorded times."""


def model_size_bytes(model: object) -> int:
    """Size of a fitted model once serialised.

    Args:
        model: Fitted model.

    Returns:
        Number of bytes of its pickle.
    """
    return len(pickle.dumps(model))


def fold_cost(
    model: Any, fit_time_s: float, predict_time_s: float, n_rows: int
) -> dict[str, float | int | None]:
    """Cost record of one fold.

    Args:
        model: Fitted model (``BaseModel``).
        fit_time_s: Wall time of ``fit``.
        predict_time_s: Wall time of ``predict``.
        n_rows: Number of predicted station-days.

    Returns:
        One value per field of :data:`COST_FIELDS` (None when the model reports nothing).
    """
    reported = model.cost_info()
    per_1k = MS_PER_S * predict_time_s * ROWS_PER_UNIT / n_rows if n_rows else None
    return {
        FIT_TIME: round(fit_time_s, DIGITS),
        PREDICT_TIME: round(predict_time_s, DIGITS),
        PREDICT_MS_PER_1K: None if per_1k is None else round(per_1k, DIGITS),
        MODEL_SIZE: model_size_bytes(model),
        **{key: reported.get(key) for key in MODEL_REPORTED},
    }


def _as_float(value: Any) -> float | None:
    """Convert a history value (number or CSV string) to float.

    Args:
        value: Raw value.

    Returns:
        The number, or None for missing values.
    """
    if value is None or value == "":
        return None
    return float(value)


def summarise_cost(history: list[Mapping[str, Any]]) -> dict[str, float | None]:
    """Run-level cost from the per-fold history (sum of times, median of the rest).

    Args:
        history: Fold rows (values may be strings when read back from CSV).

    Returns:
        One value per field of :data:`COST_FIELDS`; None when no fold reports it.
    """
    summary: dict[str, float | None] = {}
    for field in COST_FIELDS:
        values = [v for v in (_as_float(row.get(field)) for row in history) if v is not None]
        if not values:
            summary[field] = None
        elif field in SUMMED_FIELDS:
            summary[field] = round(sum(values), DIGITS)
        else:
            summary[field] = float(statistics.median(values))
    return summary


def pareto_front(table: pd.DataFrame, metric: str, cost: str) -> pd.Series:
    """Flag the rows that no other row beats on both the metric and the cost (lower is better).

    Args:
        table: One row per configuration (e.g. the ``lw aggregate`` leaderboard).
        metric: Error column (e.g. ``cb_mae_main``).
        cost: Cost column (e.g. ``fit_time_s``).

    Returns:
        Boolean series aligned with ``table``; rows with a missing value are never on the front.
    """
    on_front = pd.Series(False, index=table.index)
    valid = table[[metric, cost]].dropna()
    for index, row in valid.iterrows():
        dominated = (
            (valid[metric] <= row[metric])
            & (valid[cost] <= row[cost])
            & ((valid[metric] < row[metric]) | (valid[cost] < row[cost]))
        )
        on_front[index] = not dominated.any()
    return on_front
