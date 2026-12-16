"""Feature tables shared by the models.

For now only the raw daily inputs (feature set (A) of PROJECT_DEFINITION §6.1); engineered
physics features are added here after the EDA.
"""

import pandas as pd

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DAILY_TARGET, DATE_COLUMN, STATION_COLUMN

STATION_FEATURES = ("latitude", "longitude", "altitude")
"""Station descriptors added to the daily inputs (no station id, no climate type: DEC-011)."""

NON_FEATURE_COLUMNS = frozenset({STATION_COLUMN, DATE_COLUMN, DAILY_TARGET})
"""Daily columns that are never inputs."""


def daily_features(bundle: DataBundle, columns: list[str] | None = None) -> pd.DataFrame:
    """Raw numeric daily inputs plus station descriptors, one row per row of ``bundle.daily``.

    Args:
        bundle: Data to describe.
        columns: Feature columns to return, e.g. those learned in ``fit``; missing ones are NaN.
            None selects every numeric daily input plus :data:`STATION_FEATURES`.

    Returns:
        Feature frame aligned with ``bundle.daily`` (fresh index).
    """
    stations = bundle.stations.set_index(STATION_COLUMN)
    frame = bundle.daily.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in bundle.daily])
    frame = frame.select_dtypes("number").reset_index(drop=True)
    station_ids = bundle.daily[STATION_COLUMN].reset_index(drop=True)
    for column in STATION_FEATURES:
        frame[column] = station_ids.map(stations[column]).astype(float)
    if columns is None:
        return frame
    return frame.reindex(columns=columns)
