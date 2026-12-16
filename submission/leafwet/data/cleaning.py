"""Input cleaning of D-clean-inputs (DEC-034), identical in ``fit`` and ``predict``.

Order of the rules (limits in ``configs/data.yaml``):

1. Impossible values (above ``daily_max`` / ``hourly_max``) become NaN; each one is counted for
   its station-day.
2. A station-day with impossible values in at least ``corrupt_min_variables`` variables (daily
   and hourly together) is corrupted: all its inputs become NaN (the day is flagged by
   :mod:`leafwet.data.prepare`). Targets are kept, so the day can still be scored on all days.
3. Rounding overshoots are clipped (``daily_clip`` / ``hourly_clip``), and hourly ``u8`` (the
   80–90 % band) is lowered so that ``u8 + u9`` ≤ 1.

The rules are row-wise (no statistic is learned), so cleaning a whole bundle once and splitting
it afterwards equals cleaning each part. No hour-to-hour jump rule (DEC-034).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd

from leafwet.config import DataConfig
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_TARGET,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOUR_START_COLUMN,
    HOURLY_TARGET,
    STATION_COLUMN,
)

KEYS = [STATION_COLUMN, DATE_COLUMN]
"""Columns identifying a station-day."""

DAILY_NON_INPUTS = frozenset({STATION_COLUMN, DATE_COLUMN, DAILY_TARGET})
"""Daily columns that are not inputs (never blanked on corrupted days)."""

HOURLY_NON_INPUTS = frozenset(
    {STATION_COLUMN, DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN, HOURLY_TARGET}
)
"""Hourly columns that are not inputs (never blanked on corrupted days)."""

HOURLY_BAND = ("u8", "u9")
"""Hourly humidity bands (80–90 %, > 90 %) whose sum cannot exceed one hour."""

RANGE_LENGTH = 2
"""Number of bounds of a clipping range."""


@dataclass(frozen=True)
class CleaningRules:
    """Limits of the input cleaning.

    Attributes:
        daily_clip: Daily variable → (low, high) clipping range.
        hourly_clip: Hourly variable → (low, high) clipping range.
        daily_max: Daily variable → largest possible value.
        hourly_max: Hourly variable → largest possible value.
        corrupt_min_variables: Impossible variables that make a station-day corrupted.
    """

    daily_clip: Mapping[str, tuple[float, float]]
    hourly_clip: Mapping[str, tuple[float, float]]
    daily_max: Mapping[str, float]
    hourly_max: Mapping[str, float]
    corrupt_min_variables: int

    @classmethod
    def from_config(cls, config: DataConfig) -> Self:
        """Read and validate the limits of the data configuration.

        Args:
            config: Data configuration.

        Returns:
            The rules.

        Raises:
            ValueError: If a clipping range does not have two ordered bounds, or the corruption
                threshold is below 1.
        """
        ranges = {}
        for name, clip in (("daily_clip", config.daily_clip), ("hourly_clip", config.hourly_clip)):
            for column, bounds in clip.items():
                if len(bounds) != RANGE_LENGTH or bounds[0] > bounds[1]:
                    raise ValueError(f"{name}.{column} must be [low, high], got {list(bounds)}")
            ranges[name] = {column: (float(lo), float(hi)) for column, (lo, hi) in clip.items()}
        if config.corrupt_min_variables < 1:
            raise ValueError("corrupt_min_variables must be at least 1")
        return cls(
            daily_clip=ranges["daily_clip"],
            hourly_clip=ranges["hourly_clip"],
            daily_max=dict(config.daily_max),
            hourly_max=dict(config.hourly_max),
            corrupt_min_variables=config.corrupt_min_variables,
        )


@dataclass(frozen=True)
class CleanedData:
    """Result of :func:`clean_bundle`.

    Attributes:
        bundle: Cleaned bundle (same rows and columns as the input).
        corrupted: Station-days whose inputs were blanked (``station_id``, ``date``).
        impossible: One row per impossible value turned into NaN: ``station_id``, ``date``,
            ``variable`` (for reports).
    """

    bundle: DataBundle
    corrupted: pd.DataFrame
    impossible: pd.DataFrame


def _blank_impossible(
    frame: pd.DataFrame, limits: Mapping[str, float]
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Turn values above their limit into NaN.

    Args:
        frame: Daily or hourly frame.
        limits: Variable → largest possible value.

    Returns:
        The new frame and, per variable, the station-days where it had an impossible value.
    """
    frame = frame.copy()
    hits = []
    for column, high in limits.items():
        if column not in frame:
            continue
        bad = (frame[column] > high).to_numpy()
        if bad.any():
            hits.append(frame.loc[bad, KEYS].assign(variable=column))
            frame.loc[bad, column] = np.nan
    return frame, hits


def _clip(frame: pd.DataFrame, ranges: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    """Clip variables to their range (missing values stay missing).

    Args:
        frame: Daily or hourly frame.
        ranges: Variable → (low, high).

    Returns:
        The clipped frame.
    """
    frame = frame.copy()
    for column, (low, high) in ranges.items():
        if column in frame:
            frame[column] = frame[column].clip(low, high)
    return frame


def _cap_hourly_band(hourly: pd.DataFrame) -> pd.DataFrame:
    """Lower hourly ``u8`` so that ``u8 + u9`` ≤ 1 (rounding overshoot of two fractions).

    Args:
        hourly: Hourly frame.

    Returns:
        The corrected frame.
    """
    low_band, high_band = HOURLY_BAND
    if low_band not in hourly or high_band not in hourly:
        return hourly
    hourly = hourly.copy()
    excess = (hourly[low_band] + hourly[high_band] - 1).clip(lower=0).fillna(0)
    hourly[low_band] = hourly[low_band] - excess
    return hourly


def _blank_days(
    frame: pd.DataFrame, days: pd.MultiIndex, non_inputs: frozenset[str]
) -> pd.DataFrame:
    """Set every input of some station-days to NaN.

    Args:
        frame: Daily or hourly frame.
        days: Station-days to blank.
        non_inputs: Columns kept as they are (keys, targets).

    Returns:
        The new frame.
    """
    if days.empty:
        return frame
    rows = pd.MultiIndex.from_frame(frame[KEYS]).isin(days)
    if not rows.any():
        return frame
    frame = frame.copy()
    inputs = [column for column in frame.columns if column not in non_inputs]
    frame.loc[rows, inputs] = np.nan
    return frame


def clean_bundle(bundle: DataBundle, rules: CleaningRules) -> CleanedData:
    """Apply the input cleaning to a bundle (training or test).

    Args:
        bundle: Raw bundle.
        rules: Cleaning limits.

    Returns:
        The cleaned bundle, the corrupted station-days and the list of impossible values.
    """
    daily, daily_hits = _blank_impossible(bundle.daily, rules.daily_max)
    hourly, hourly_hits = _blank_impossible(bundle.hourly, rules.hourly_max)
    hits = [*daily_hits, *hourly_hits]
    impossible = (
        pd.concat(hits, ignore_index=True).drop_duplicates()
        if hits
        else pd.DataFrame(columns=[*KEYS, "variable"])
    )
    per_day = impossible.groupby(KEYS)["variable"].nunique()
    corrupted_days = per_day[per_day >= rules.corrupt_min_variables].index
    daily = _blank_days(daily, corrupted_days, DAILY_NON_INPUTS)
    hourly = _blank_days(hourly, corrupted_days, HOURLY_NON_INPUTS)
    daily = _clip(daily, rules.daily_clip)
    hourly = _cap_hourly_band(_clip(hourly, rules.hourly_clip))
    corrupted = corrupted_days.to_frame(index=False) if len(corrupted_days) else None
    if corrupted is None:
        corrupted = pd.DataFrame({STATION_COLUMN: pd.Series(dtype=str), DATE_COLUMN: []})
    return CleanedData(DataBundle(daily, hourly, bundle.stations), corrupted, impossible)
