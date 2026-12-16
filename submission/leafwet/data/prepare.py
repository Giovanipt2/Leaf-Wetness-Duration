"""Data preparation applied by the runner to every model (the common contract, DEC-052).

One call per run, before the folds:

1. sensor-failure flags on the raw bundle (:mod:`leafwet.data.sensor`);
2. input cleaning (:mod:`leafwet.data.cleaning`); corrupted days are flagged too;
3. the regime option of the model (:class:`~leafwet.config.DataOptions`, DEC-040), which may add
   the ``post_2018`` input column.

Then, per fold, targets are **masked, never deleted**: a hidden day keeps its inputs (so the lags,
night windows and hourly sequences of its neighbours stay intact) and only its ``dh`` and its
hourly ``h`` become NaN.

* Training bundle: targets hidden on flagged days (unless ``drop_flagged`` is False) and on the
  days excluded by the regime option; hourly ``h`` is also hidden on every day whose ``dh`` is
  unknown (D-hourly-target).
* Validation bundle given to ``fit`` (early stopping only): targets kept only on the main subset,
  clean days of years ≥ 2019, the same days the models are ranked on.
* Bundle given to ``predict``: every target removed.

``predict`` at test time only needs :func:`prepare_inputs` (cleaning + regime column): the
flags use ``dh`` and do not exist for the test years.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leafwet.config import DataConfig, DataOptions
from leafwet.data.bundle import DataBundle
from leafwet.data.cleaning import CleaningRules, clean_bundle
from leafwet.data.constants import (
    DAILY_TARGET,
    DATE_COLUMN,
    FLAGGED_COLUMN,
    HOURLY_TARGET,
    MAIN_METRIC_MIN_YEAR,
    STATION_COLUMN,
)
from leafwet.data.sensor import ANY_FLAG, SensorRules, sensor_flags

KEYS = [STATION_COLUMN, DATE_COLUMN]
"""Columns identifying a station-day."""

REGIME_COLUMN = "post_2018"
"""Input column of the regime indicator (variants ``indicator`` and ``drop_2018``)."""

REGIME_START = pd.Timestamp("2018-07-01")
"""First day of the post-2018 measurement regime (DEC-040)."""

TRANSITION_YEAR = 2018
"""Year of the regime change, dropped by the ``drop_2018`` variant."""

REGIMES = ("drop_pre", "indicator", "drop_2018", "none")
"""Accepted values of :attr:`DataOptions.regime`."""


@dataclass(frozen=True)
class PreparedData:
    """Training data of one run, before the folds.

    Attributes:
        bundle: Cleaned bundle with the regime column if any; targets are not masked (they are
            the truth written to the OOF files).
        flagged: Station-days flagged as sensor failures or corrupted (``station_id``,
            ``date``): never scored in the clean metrics.
        hidden: Station-days whose targets are hidden from training (flags if
            ``drop_flagged``, plus the days excluded by the regime option).
    """

    bundle: DataBundle
    flagged: pd.MultiIndex
    hidden: pd.MultiIndex


def check_options(options: DataOptions) -> None:
    """Validate the data options of a model.

    Args:
        options: Data options.

    Raises:
        ValueError: If the regime is unknown.
    """
    if options.regime not in REGIMES:
        raise ValueError(f"data.regime must be one of {REGIMES}, got {options.regime!r}")


def regime_indicator(dates: pd.Series, regime: str) -> pd.Series | None:
    """Regime indicator of each day, or None when the variant has no indicator.

    Args:
        dates: Dates.
        regime: Regime variant.

    Returns:
        1 in the post-2018 regime and 0 before (``indicator``: from 2018-07-01; ``drop_2018``:
        from 2019), as floats; None for ``drop_pre`` and ``none``.
    """
    if regime == "indicator":
        return (dates >= REGIME_START).astype(float)
    if regime == "drop_2018":
        return (dates.dt.year > TRANSITION_YEAR).astype(float)
    return None


def regime_hidden(dates: pd.Series, regime: str) -> np.ndarray:
    """Days whose target the regime variant hides from training.

    Args:
        dates: Dates.
        regime: Regime variant.

    Returns:
        Boolean array: before 2018-07-01 for ``drop_pre``, the year 2018 for ``drop_2018``,
        nothing otherwise.
    """
    if regime == "drop_pre":
        return (dates < REGIME_START).to_numpy()
    if regime == "drop_2018":
        return (dates.dt.year == TRANSITION_YEAR).to_numpy()
    return np.zeros(len(dates), dtype=bool)


def add_regime_column(bundle: DataBundle, regime: str) -> DataBundle:
    """Add the ``post_2018`` input column when the regime variant uses one.

    Args:
        bundle: Bundle.
        regime: Regime variant.

    Returns:
        The bundle, with ``post_2018`` in ``daily`` for ``indicator`` and ``drop_2018``.
    """
    indicator = regime_indicator(bundle.daily[DATE_COLUMN], regime)
    if indicator is None:
        return bundle
    daily = bundle.daily.assign(**{REGIME_COLUMN: indicator.to_numpy()})
    return DataBundle(daily, bundle.hourly, bundle.stations)


def prepare_inputs(bundle: DataBundle, config: DataConfig, options: DataOptions) -> DataBundle:
    """Inputs as every model sees them, in ``fit`` and in ``predict`` (also on test data).

    Args:
        bundle: Raw bundle.
        config: Data configuration (cleaning limits).
        options: Data options of the model.

    Returns:
        Cleaned bundle with the regime column if any.
    """
    check_options(options)
    cleaned = clean_bundle(bundle, CleaningRules.from_config(config))
    return add_regime_column(cleaned.bundle, options.regime)


def _keys(frame: pd.DataFrame) -> pd.MultiIndex:
    """Station-day keys of a frame.

    Args:
        frame: Frame with ``station_id`` and ``date``.

    Returns:
        The keys as a MultiIndex.
    """
    return pd.MultiIndex.from_frame(frame[KEYS])


def prepare_training(bundle: DataBundle, config: DataConfig, options: DataOptions) -> PreparedData:
    """Flags, cleaning and regime of the training bundle (once per run).

    Args:
        bundle: Raw guarded training bundle.
        config: Data configuration (cleaning limits and flag thresholds).
        options: Data options of the model.

    Returns:
        The prepared data.
    """
    check_options(options)
    flags = sensor_flags(bundle, SensorRules.from_config(config))
    cleaned = clean_bundle(bundle, CleaningRules.from_config(config))
    flagged = _keys(flags[flags[ANY_FLAG]])
    if not cleaned.corrupted.empty:
        flagged = flagged.union(_keys(cleaned.corrupted))
    prepared = add_regime_column(cleaned.bundle, options.regime)
    daily = prepared.daily
    hidden = _keys(daily[regime_hidden(daily[DATE_COLUMN], options.regime)])
    if options.drop_flagged:
        hidden = hidden.union(flagged)
    return PreparedData(prepared, flagged, hidden)


def days_in(daily: pd.DataFrame, days: pd.MultiIndex) -> np.ndarray:
    """Tell which daily rows belong to a set of station-days.

    Args:
        daily: Daily frame.
        days: Station-days.

    Returns:
        Boolean array aligned with ``daily``.
    """
    if days.empty:
        return np.zeros(len(daily), dtype=bool)
    return _keys(daily).isin(days)


def mask_targets(bundle: DataBundle, hide: np.ndarray) -> DataBundle:
    """Hide some daily targets, and the hourly targets of every day without a known ``dh``.

    Args:
        bundle: Bundle (e.g. one fold).
        hide: Boolean array over ``bundle.daily`` rows whose ``dh`` becomes NaN.

    Returns:
        A new bundle; inputs are unchanged.
    """
    daily = bundle.daily.assign(
        **{DAILY_TARGET: bundle.daily[DAILY_TARGET].where(~np.asarray(hide, dtype=bool))}
    )
    hourly = bundle.hourly
    if HOURLY_TARGET in hourly:
        known_days = _keys(daily[daily[DAILY_TARGET].notna()])
        known = _keys(hourly).isin(known_days)
        hourly = hourly.assign(**{HOURLY_TARGET: hourly[HOURLY_TARGET].where(known)})
    return DataBundle(daily, hourly, bundle.stations)


def strip_targets(bundle: DataBundle) -> DataBundle:
    """Remove every target (the bundle given to ``predict``).

    Args:
        bundle: Bundle.

    Returns:
        A new bundle whose ``dh`` and ``h`` are all NaN.
    """
    return mask_targets(bundle, np.ones(len(bundle.daily), dtype=bool))


def main_subset(daily: pd.DataFrame, flagged: pd.MultiIndex) -> np.ndarray:
    """Rows of the main ranking subset: clean days of years ≥ 2019 (DEC-040).

    Args:
        daily: Daily frame.
        flagged: Flagged station-days.

    Returns:
        Boolean array aligned with ``daily`` (the target may still be missing on some rows).
    """
    recent = (daily[DATE_COLUMN].dt.year >= MAIN_METRIC_MIN_YEAR).to_numpy()
    return recent & ~days_in(daily, flagged)


def flagged_column(daily: pd.DataFrame, flagged: pd.MultiIndex) -> pd.Series:
    """The ``flagged`` column of the OOF files.

    Args:
        daily: Daily frame of the predicted days.
        flagged: Flagged station-days.

    Returns:
        Boolean series named ``flagged``, aligned with ``daily`` (fresh index).
    """
    return pd.Series(days_in(daily, flagged), name=FLAGGED_COLUMN)
