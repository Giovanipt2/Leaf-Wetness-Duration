"""Sensor-failure flags of the training days (D-clean-sensor, DEC-037).

A flagged day keeps its inputs but its target is hidden from training and it is left out of the
clean-day metrics (Kaggle excludes obvious sensor-failure days too). The flags use ``dh``, so
they exist only for training and evaluation: ``predict`` never needs them.

Rules (thresholds in ``configs/data.yaml``):

* ``constant_run``: at least ``constant_run_days`` identical consecutive non-zero ``dh``
  (stuck wet sensor);
* ``long_zero_run``: at least ``zero_run_days`` consecutive days at 0 h (dead sensor);
* ``dry_rainy_day``: ``dh`` = 0 with at least ``rainy_day_min_rr`` mm of civil-day rain (sum
  of the hourly ``rr``; the 06–06 daily ``rr`` would flag rain that fell outside the day);
* ``sum_mismatch``: |Σh − dh| above ``sum_mismatch_hours`` on a day with 24 hourly ``h``;
* ``h_out_of_range``: an hourly ``h`` outside [0, 1].

Flags are computed on the raw bundle, before input cleaning (which turns ``h`` > 1 into NaN).
"""

from dataclasses import dataclass
from typing import Self

import pandas as pd

from leafwet.config import DataConfig
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DAILY_TARGET, DATE_COLUMN, HOURLY_TARGET, STATION_COLUMN

FULL_DAY_HOURS = 24
"""Number of hourly values of a complete day."""

FLAG_COLUMNS = ("constant_run", "long_zero_run", "dry_rainy_day", "sum_mismatch", "h_out_of_range")
"""Flags combined into ``any_flag``."""

ANY_FLAG = "any_flag"
"""Column telling whether a day has at least one flag."""


@dataclass(frozen=True)
class SensorRules:
    """Thresholds of the sensor-failure flags.

    Attributes:
        constant_run_days: Identical consecutive non-zero ``dh`` that flag a stuck sensor.
        zero_run_days: Consecutive ``dh`` = 0 days that flag a dead sensor.
        rainy_day_min_rr: Civil-day rain (mm) from which ``dh`` = 0 is flagged.
        sum_mismatch_hours: |Σh − dh| (hours) above which a complete day is flagged.
    """

    constant_run_days: int = 7
    zero_run_days: int = 30
    rainy_day_min_rr: float = 5.0
    sum_mismatch_hours: float = 2.0

    @classmethod
    def from_config(cls, config: DataConfig) -> Self:
        """Read the thresholds of the data configuration.

        Args:
            config: Data configuration.

        Returns:
            The rules.
        """
        return cls(
            constant_run_days=config.constant_run_days,
            zero_run_days=config.zero_run_days,
            rainy_day_min_rr=config.rainy_day_min_rr,
            sum_mismatch_hours=config.sum_mismatch_hours,
        )


def constant_runs(series: pd.Series, min_days: int) -> pd.Series:
    """Flag the values inside runs of at least ``min_days`` identical consecutive values.

    Consecutive means consecutive rows: the series must be one station ordered by date. A
    missing value ends a run.

    Args:
        series: Values of one station ordered by date.
        min_days: Minimum run length.

    Returns:
        Boolean series aligned with ``series``.
    """
    change = series.ne(series.shift())
    run_id = change.cumsum()
    lengths = series.groupby(run_id).transform("size")
    return (lengths >= min_days) & series.notna()


def hourly_vs_daily(bundle: DataBundle) -> pd.DataFrame:
    """Compare ``dh`` with the sum of the hourly wetness ``h`` of the same civil day.

    Args:
        bundle: Bundle with daily and hourly frames.

    Returns:
        One row per daily row: ``dh``, ``h_sum``, ``h_hours`` (known hours), ``h_max``, ``h_min``
        and ``diff`` = ``h_sum − dh`` (NaN where no hourly ``h`` exists).
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    hourly = bundle.hourly.groupby(keys)[HOURLY_TARGET].agg(
        h_sum="sum", h_hours="count", h_max="max", h_min="min"
    )
    merged = bundle.daily[[*keys, DAILY_TARGET]].merge(hourly.reset_index(), on=keys, how="left")
    merged["diff"] = merged["h_sum"] - merged[DAILY_TARGET]
    return merged


def civil_day_rain(hourly: pd.DataFrame) -> pd.Series:
    """Rain of the civil day: sum of the hourly ``rr`` of each station-day.

    Args:
        hourly: Hourly frame.

    Returns:
        Rain (mm) indexed by station and date; NaN when no hourly value is known.
    """
    return hourly.groupby([STATION_COLUMN, DATE_COLUMN])["rr"].sum(min_count=1)


def sensor_flags(bundle: DataBundle, rules: SensorRules) -> pd.DataFrame:
    """Sensor-failure flags of every training day.

    Args:
        bundle: Raw training bundle (before input cleaning).
        rules: Thresholds.

    Returns:
        One row per daily row, sorted by station and date: ``station_id``, ``date``, ``dh``, one
        boolean column per flag of :data:`FLAG_COLUMNS` and ``any_flag``.
    """
    daily = bundle.daily.sort_values([STATION_COLUMN, DATE_COLUMN])
    target = daily[DAILY_TARGET]
    flags = daily[[STATION_COLUMN, DATE_COLUMN, DAILY_TARGET]].reset_index(drop=True)
    by_station = target.groupby(daily[STATION_COLUMN])
    constant = by_station.transform(lambda s: constant_runs(s, rules.constant_run_days))
    zero_run = by_station.transform(lambda s: constant_runs(s, rules.zero_run_days))
    flags["constant_run"] = (constant & (target != 0)).to_numpy()
    flags["long_zero_run"] = (zero_run & (target == 0)).to_numpy()
    index = pd.MultiIndex.from_frame(flags[[STATION_COLUMN, DATE_COLUMN]])
    rain = civil_day_rain(bundle.hourly).reindex(index).to_numpy()
    flags["dry_rainy_day"] = (target == 0).to_numpy() & (rain >= rules.rainy_day_min_rr)
    consistency = hourly_vs_daily(bundle).set_index([STATION_COLUMN, DATE_COLUMN]).reindex(index)
    complete = consistency["h_hours"].to_numpy() == FULL_DAY_HOURS
    mismatch = consistency["diff"].abs().to_numpy() > rules.sum_mismatch_hours
    flags["sum_mismatch"] = complete & mismatch
    flags["h_out_of_range"] = (consistency["h_max"].to_numpy() > 1) | (
        consistency["h_min"].to_numpy() < 0
    )
    flags[ANY_FLAG] = flags[list(FLAG_COLUMNS)].any(axis=1)
    for column in (*FLAG_COLUMNS, ANY_FLAG):
        flags[column] = flags[column].astype(bool)
    return flags


__all__ = [
    "ANY_FLAG",
    "FLAG_COLUMNS",
    "SensorRules",
    "civil_day_rain",
    "constant_runs",
    "hourly_vs_daily",
    "sensor_flags",
]
