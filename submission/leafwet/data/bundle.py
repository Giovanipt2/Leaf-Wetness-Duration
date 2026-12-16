"""``DataBundle``: the daily, hourly and station frames of a set of stations and years.

A bundle is the single object every harness model consumes (DEC-014). It is created only by the
guarded loaders of :mod:`leafwet.data.loaders`; folds then narrow it down with
:meth:`DataBundle.filter`, which keeps the three frames consistent.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from leafwet.data.constants import DATE_COLUMN, STATION_COLUMN


@dataclass(frozen=True)
class DataBundle:
    """Daily, hourly and station data of the same stations.

    Attributes:
        daily: One row per station-day; columns ``station_id``, ``date`` and the daily variables.
        hourly: One row per station-day-hour; columns ``station_id``, ``date``, ``heure``,
            ``hour_start`` and the hourly variables.
        stations: One row per station of ``daily``; ``station_id``, name, altitude, longitude,
            latitude.
    """

    daily: pd.DataFrame
    hourly: pd.DataFrame
    stations: pd.DataFrame

    @property
    def station_ids(self) -> list[str]:
        """Sorted identifiers of the stations in the bundle."""
        return sorted(self.stations[STATION_COLUMN].unique())

    @property
    def years(self) -> list[int]:
        """Sorted years present in the daily or hourly data."""
        years = set(self.daily[DATE_COLUMN].dt.year) | set(self.hourly[DATE_COLUMN].dt.year)
        return sorted(int(year) for year in years)

    def filter(
        self,
        stations: Iterable[str] | None = None,
        years: Iterable[int] | None = None,
    ) -> "DataBundle":
        """Return a new bundle restricted to some stations and/or years.

        Args:
            stations: Station identifiers to keep; None keeps every station.
            years: Calendar years to keep; None keeps every year.

        Returns:
            A bundle whose three frames are filtered consistently (fresh indexes).
        """
        station_set = None if stations is None else {str(station) for station in stations}
        year_set = None if years is None else {int(year) for year in years}

        def keep(frame: pd.DataFrame, by_date: bool = True) -> pd.DataFrame:
            """Filter one frame.

            Args:
                frame: Frame with a ``station_id`` column (and ``date`` if ``by_date``).
                by_date: Whether the year filter applies to this frame.

            Returns:
                The filtered copy.
            """
            mask = pd.Series(True, index=frame.index)
            if station_set is not None:
                mask &= frame[STATION_COLUMN].isin(station_set)
            if by_date and year_set is not None:
                mask &= frame[DATE_COLUMN].dt.year.isin(year_set)
            return frame.loc[mask].reset_index(drop=True)

        return DataBundle(
            daily=keep(self.daily),
            hourly=keep(self.hourly),
            stations=keep(self.stations, by_date=False),
        )
