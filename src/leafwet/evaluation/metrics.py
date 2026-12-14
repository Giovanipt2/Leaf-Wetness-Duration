"""Pure metric functions on out-of-fold predictions (DEC-023).

Input frames follow the OOF format (PROJECT_DEFINITION §5.4): ``station_id``, ``date``,
``dh_true``, ``dh_pred`` (and ``fold``). Rows whose truth is missing are ignored, as on Kaggle;
a missing prediction where the truth exists is an error.

Primary metric, :func:`climate_balanced_mae`, mirrors the private leaderboard (one station per
climate type, types weighted equally): MAE of each station, averaged over the stations of each
climate type, then averaged over the 7 test types. Stations outside the typology are reported
separately (``outside_mae``) and never enter the primary metric.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from leafwet.data.climate import OUTSIDE_GROUP, TEST_CLIMATE_GROUPS
from leafwet.data.constants import DATE_COLUMN, STATION_COLUMN

TRUE_COLUMN = "dh_true"
"""Observed daily leaf wetness duration."""

PRED_COLUMN = "dh_pred"
"""Predicted daily leaf wetness duration."""

GROUP_COLUMN = "climate"
"""Climate group column added to per-station tables."""


def _scored_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the rows that can be scored and validate them.

    Args:
        frame: OOF-like frame.

    Returns:
        Rows with a known truth, with an ``abs_error`` and an ``error`` (pred − true) column.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If no row has a truth, or a scored row has no prediction.
    """
    missing = [c for c in (STATION_COLUMN, TRUE_COLUMN, PRED_COLUMN) if c not in frame]
    if missing:
        raise KeyError(f"missing columns: {missing}")
    rows = frame.loc[frame[TRUE_COLUMN].notna()]
    if rows.empty:
        raise ValueError("no row with a known truth to score")
    if rows[PRED_COLUMN].isna().any():
        raise ValueError(f"{int(rows[PRED_COLUMN].isna().sum())} scored rows have no prediction")
    error = rows[PRED_COLUMN].to_numpy(float) - rows[TRUE_COLUMN].to_numpy(float)
    return rows.assign(error=error, abs_error=np.abs(error))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error, ignoring positions where the truth is NaN.

    Args:
        y_true: Observed values.
        y_pred: Predicted values (same length).

    Returns:
        The MAE in hours.

    Raises:
        ValueError: If lengths differ, nothing can be scored or a scored prediction is NaN.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    known = ~np.isnan(y_true)
    if not known.any():
        raise ValueError("no row with a known truth to score")
    if np.isnan(y_pred[known]).any():
        raise ValueError("a scored prediction is NaN")
    return float(np.mean(np.abs(y_pred[known] - y_true[known])))


def per_station(frame: pd.DataFrame, groups: Mapping[str, str] | None = None) -> pd.DataFrame:
    """MAE and bias of each station.

    Args:
        frame: OOF-like frame.
        groups: Optional station → climate group, added as a column.

    Returns:
        One row per station: ``station_id``, ``n_days``, ``mae``, ``bias`` (mean of pred − true)
        and ``climate`` when ``groups`` is given.

    Raises:
        ValueError: If a station is missing from ``groups``.
    """
    rows = _scored_rows(frame)
    table = (
        rows.groupby(STATION_COLUMN, sort=True)
        .agg(n_days=("abs_error", "size"), mae=("abs_error", "mean"), bias=("error", "mean"))
        .reset_index()
    )
    if groups is not None:
        unknown = sorted(set(table[STATION_COLUMN]) - set(groups))
        if unknown:
            raise ValueError(f"stations without climate group: {unknown}")
        table[GROUP_COLUMN] = table[STATION_COLUMN].map(groups)
    return table


def per_climate(frame: pd.DataFrame, groups: Mapping[str, str]) -> pd.DataFrame:
    """MAE of each climate group, as the mean of its stations' MAEs.

    Args:
        frame: OOF-like frame.
        groups: Station → climate group.

    Returns:
        One row per group present: ``climate``, ``n_stations``, ``n_days``, ``mae``.
    """
    stations = per_station(frame, groups)
    return (
        stations.groupby(GROUP_COLUMN, sort=True)
        .agg(n_stations=(STATION_COLUMN, "size"), n_days=("n_days", "sum"), mae=("mae", "mean"))
        .reset_index()
    )


def climate_balanced_mae(frame: pd.DataFrame, groups: Mapping[str, str]) -> float:
    """Primary metric: mean over the test climate types of the per-type MAE.

    Args:
        frame: OOF-like frame.
        groups: Station → climate group.

    Returns:
        The climate-balanced MAE in hours, over the test types present in ``frame``.

    Raises:
        ValueError: If no station of a test climate type is present.
    """
    table = per_climate(frame, groups)
    scored = table[table[GROUP_COLUMN].isin(TEST_CLIMATE_GROUPS)]
    if scored.empty:
        raise ValueError("no station of a test climate type to score")
    return float(scored["mae"].mean())


def per_month(frame: pd.DataFrame) -> pd.DataFrame:
    """MAE of each calendar month (all stations pooled).

    Args:
        frame: OOF-like frame with a ``date`` column.

    Returns:
        One row per month present: ``month`` (1–12), ``n_days``, ``mae``.
    """
    rows = _scored_rows(frame)
    return (
        rows.groupby(rows[DATE_COLUMN].dt.month.rename("month"), sort=True)
        .agg(n_days=("abs_error", "size"), mae=("abs_error", "mean"))
        .reset_index()
    )


def summarise(frame: pd.DataFrame, groups: Mapping[str, str]) -> dict[str, Any]:
    """Headline numbers of an OOF frame (written to ``metrics.json`` from step 1.6 on).

    Args:
        frame: OOF-like frame.
        groups: Station → climate group.

    Returns:
        ``climate_balanced_mae`` (primary), ``mae`` and ``bias`` over all scored rows,
        ``outside_mae`` (stations outside the typology, None if absent), ``n_days``,
        ``n_stations`` and ``missing_test_climates`` (test types absent from ``frame``).
    """
    rows = _scored_rows(frame)
    table = per_climate(frame, groups)
    outside = table.loc[table[GROUP_COLUMN] == OUTSIDE_GROUP, "mae"]
    present = set(table[GROUP_COLUMN])
    return {
        "climate_balanced_mae": climate_balanced_mae(frame, groups),
        "mae": float(rows["abs_error"].mean()),
        "bias": float(rows["error"].mean()),
        "outside_mae": float(outside.iloc[0]) if not outside.empty else None,
        "n_days": int(len(rows)),
        "n_stations": int(rows[STATION_COLUMN].nunique()),
        "missing_test_climates": [g for g in TEST_CLIMATE_GROUPS if g not in present],
    }
