"""Calendar-safe lags: look back by date, never by row position (DEC-012).

The data have gaps: the training years skip 2024, the test years skip 2025, and some days are
missing inside a year. A row shift (``groupby().shift()``) would silently make 2025-01-01 look
back at 2023-12-31, or 2026-01-01 at 2024-12-31. :func:`lag_by_date` matches on the actual
previous date, so the lag is NaN whenever that day is not in the frame.
"""

from collections.abc import Sequence

import pandas as pd

from leafwet.data.constants import DATE_COLUMN, STATION_COLUMN

LAG_SUFFIX = "_lag{days}"
"""Suffix template of the lagged column names."""


def lag_by_date(frame: pd.DataFrame, columns: Sequence[str], days: int = 1) -> pd.DataFrame:
    """Return the values of ``columns`` observed ``days`` calendar days earlier, per station.

    Args:
        frame: Daily frame with ``station_id`` and ``date`` columns (one row per station-day).
        columns: Columns to lag.
        days: Positive number of calendar days to look back.

    Returns:
        Frame aligned with ``frame``'s index, one column ``<name>_lag<days>`` per input column;
        NaN where the earlier day is absent.

    Raises:
        ValueError: If ``days`` is not positive or the frame has duplicate station-days.
    """
    if days <= 0:
        raise ValueError(f"days must be positive, got {days}")
    keys = [STATION_COLUMN, DATE_COLUMN]
    if frame.duplicated(keys).any():
        raise ValueError("frame has duplicate (station_id, date) rows")
    renamed = {column: column + LAG_SUFFIX.format(days=days) for column in columns}
    earlier = frame[keys + list(columns)].rename(columns=renamed)
    earlier[DATE_COLUMN] = earlier[DATE_COLUMN] + pd.Timedelta(days=days)
    merged = frame[keys].merge(earlier, on=keys, how="left", validate="one_to_one")
    merged.index = frame.index
    return merged[list(renamed.values())]
