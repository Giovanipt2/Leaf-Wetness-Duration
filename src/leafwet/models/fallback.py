"""Last-resort prediction so that ``predict`` never returns NaN (D-coverage, DEC-033).

:class:`MonthClimateMedian` learns, in ``fit`` and from the training targets only, the median
``dh`` of each calendar month × climate type, with the month median and the overall median as
further fallbacks (a station of unknown type, a month without data). A model fills its missing
predictions with it::

    fallback = MonthClimateMedian(prediction_groups()).fit(train.daily)
    predictions = fallback.fill(predictions, bundle.daily)

The climate type is used here only as a grouping of the fallback table, never as a feature of a
model (DEC-011).
"""

from collections.abc import Mapping
from typing import Self

import numpy as np
import pandas as pd

from leafwet.data.constants import DAILY_TARGET, DATE_COLUMN, STATION_COLUMN

MONTH = "month"
"""Calendar month column of the fallback tables."""

GROUP = "group"
"""Climate group column of the fallback tables."""


class MonthClimateMedian:
    """Median ``dh`` per calendar month × climate type, learned from training targets.

    Attributes:
        groups: Station → climate group, for every station that may be predicted.
    """

    def __init__(self, groups: Mapping[str, str]) -> None:
        """Store the station groups.

        Args:
            groups: Station → climate group (training and test stations,
                :func:`~leafwet.data.climate.prediction_groups`).
        """
        self.groups = dict(groups)

    def _keys(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Month and climate group of each daily row.

        Args:
            daily: Daily frame.

        Returns:
            Frame with ``month`` and ``group`` (None for a station of unknown type).
        """
        return pd.DataFrame(
            {
                MONTH: daily[DATE_COLUMN].dt.month.to_numpy(),
                GROUP: daily[STATION_COLUMN].map(self.groups).to_numpy(),
            }
        )

    def fit(self, daily: pd.DataFrame) -> Self:
        """Learn the medians from the known targets.

        Args:
            daily: Training daily frame (rows with a missing ``dh`` are ignored).

        Returns:
            The fitted fallback.

        Raises:
            ValueError: If no training row has a known target.
        """
        known = daily[DAILY_TARGET].notna().to_numpy()
        if not known.any():
            raise ValueError("the fallback needs at least one known target")
        table = self._keys(daily).assign(target=daily[DAILY_TARGET].to_numpy())[known]
        self.by_month_group_ = table.groupby([MONTH, GROUP])["target"].median().to_dict()
        self.by_month_ = table.groupby(MONTH)["target"].median().to_dict()
        self.overall_ = float(table["target"].median())
        return self

    def predict(self, daily: pd.DataFrame) -> np.ndarray:
        """Fallback value of each daily row (never NaN).

        Args:
            daily: Daily frame to predict.

        Returns:
            One value per row: month × type median, else month median, else overall median.
        """
        keys = self._keys(daily)
        values = [
            self.by_month_group_.get((month, group), self.by_month_.get(month, self.overall_))
            for month, group in zip(keys[MONTH], keys[GROUP], strict=True)
        ]
        return np.asarray(values, dtype=float)

    def fill(self, predictions: np.ndarray, daily: pd.DataFrame) -> np.ndarray:
        """Replace missing predictions by the fallback value.

        Args:
            predictions: Model predictions aligned with ``daily``.
            daily: Daily frame of the predicted days.

        Returns:
            The predictions without NaN.
        """
        values = np.asarray(predictions, dtype=float).copy()
        missing = np.isnan(values)
        if missing.any():
            values[missing] = self.predict(daily.loc[missing])
        return values
