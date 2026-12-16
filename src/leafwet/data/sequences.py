"""Hourly sequences of the sequence models (family E, DEC-057); NumPy only (no PyTorch, DEC-026).

One sample = one station-day D. Its input is the window of hourly values from ``window_hours``
before D to the end of D (``window_hours + 24`` steps), its targets are ``dh`` of D and the 24
hourly ``h`` of D (masked like the contract, DEC-052), and it carries a context vector of the day.

To keep memory low, the windows are never copied: each station's hours are laid on a complete
hourly grid (gaps → NaN), padded in front with ``MAX_WINDOW_HOURS`` empty hours so that a window
never reads the previous station, and every day only stores the grid index of its last hour.
Batches are gathered by index arithmetic (:func:`window_indices`).

Hourly channels (EDA decisions): raw ``t``, ``u``, ``log1p(rr)`` (D-normalisation), ``rg``,
wind (m/s), ``i5``, ``u8``, ``u9``, and the physics dew-point depression and vapour-pressure
deficit (D-features); time channels: hour of day (sine, cosine) and night (``rg`` = 0, clock
fallback). Context (``"basic"``): the day's raw daily inputs, site and calendar; ``"full"``: the
daily feature table of family B (:func:`~leafwet.data.build.build_features`). With ``era5``, the
ERA5 reanalysis channels of :data:`ERA5_CHANNELS` follow the value channels (DEC-062).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leafwet.data.build import FeatureOptions, build_features
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_TARGET,
    DATE_COLUMN,
    HOUR_START_COLUMN,
    HOURLY_TARGET,
    STATION_COLUMN,
)
from leafwet.data.engineered import (
    KMH_PER_MS,
    NIGHT_END_HOUR,
    NIGHT_START_HOUR,
    dew_point,
    vapour_pressure_deficit,
)
from leafwet.data.era5 import ensure_era5

VALUE_CHANNELS = ("t", "u", "rr", "rg", "wind", "i5", "u8", "u9", "dpd", "vpd")
"""Hourly value channels (standardised, NaN → 0 plus a mask channel)."""

PHYSICS_CHANNELS = ("dpd", "vpd")
"""Physics channels (dew-point depression, vapour-pressure deficit), removed with
``physics=False`` (ablation of the physics contribution in the code kit)."""

ERA5_CHANNELS = ("e5_cc", "e5_ccl", "e5_blh", "e5_tcwv", "e5_ws", "e5_sm", "e5_dpd")
"""ERA5 value channels (``era5``): total and low cloud cover, ``log1p`` boundary-layer height,
water vapour, 10 m wind, top-soil moisture and 2 m dew-point depression of the reanalysis."""

TIME_CHANNELS = ("hour_sin", "hour_cos", "night")
"""Hourly time channels (never missing)."""

HOURS_PER_DAY = 24
"""Hours of the predicted day."""

MAX_LOOKAHEAD_HOURS = 24
"""Longest look-ahead after the day (inputs of D+1 only; nowcasting, DEC-061)."""

MAX_WINDOW_HOURS = 168
"""Longest look-back before the day (hours; 96 h was the upper bound of the overnight study)."""

CONTEXT_MODES = ("basic", "full")
"""Accepted context modes."""

MIN_STD = 1e-6
"""Lower bound of a standard deviation."""


@dataclass(frozen=True)
class SequenceData:
    """Hourly grid and day index of one bundle.

    Attributes:
        values: Raw value channels on the padded grid, ``[n_hours, n_channels]``
            (:data:`VALUE_CHANNELS`, then :data:`ERA5_CHANNELS` with ``era5``).
        time: Time channels on the grid, ``[n_hours, len(TIME_CHANNELS)]``.
        hourly_target: ``h`` on the grid (NaN when unknown or masked), ``[n_hours]``.
        day_end: Grid index of the last hour (``heure`` 24) of each day, aligned with
            ``bundle.daily``.
        daily_target: ``dh`` of each day (NaN when unknown or masked).
        context: Raw context features of each day, ``[n_days, n_context]``.
        context_names: Names of the context columns.
    """

    values: np.ndarray
    time: np.ndarray
    hourly_target: np.ndarray
    day_end: np.ndarray
    daily_target: np.ndarray
    context: np.ndarray
    context_names: tuple[str, ...]


def channel_names(era5: bool = False, physics: bool = True) -> tuple[str, ...]:
    """Names of the value channels.

    Args:
        era5: Whether the ERA5 channels follow the station channels.
        physics: Whether the :data:`PHYSICS_CHANNELS` are kept.

    Returns:
        :data:`VALUE_CHANNELS` (without the physics channels when ``physics`` is False), plus
        :data:`ERA5_CHANNELS` with ``era5``.
    """
    station = (
        VALUE_CHANNELS
        if physics
        else tuple(name for name in VALUE_CHANNELS if name not in PHYSICS_CHANNELS)
    )
    return station + ERA5_CHANNELS if era5 else station


def _hourly_channels(hourly: pd.DataFrame, era5: bool = False) -> pd.DataFrame:
    """Value channels of each hourly row.

    Args:
        hourly: Hourly frame (cleaned inputs; with the ERA5 columns when ``era5``).
        era5: Add the :data:`ERA5_CHANNELS`.

    Returns:
        Frame aligned with ``hourly`` with :func:`channel_names` (NaN where an input is absent).
    """

    def column(name: str) -> np.ndarray:
        return (
            hourly[name].to_numpy(dtype=float) if name in hourly else np.full(len(hourly), np.nan)
        )

    t, u = column("t"), column("u")
    channels = pd.DataFrame(
        {
            "t": t,
            "u": u,
            "rr": np.log1p(np.clip(column("rr"), 0, None)),
            "rg": column("rg"),
            "wind": column("vt") / KMH_PER_MS,
            "i5": column("i5"),
            "u8": column("u8"),
            "u9": column("u9"),
            "dpd": t - dew_point(t, u),
            "vpd": vapour_pressure_deficit(t, u),
        }
    )
    if era5:
        channels = channels.assign(
            e5_cc=column("e5_cc"),
            e5_ccl=column("e5_ccl"),
            e5_blh=np.log1p(np.clip(column("e5_blh"), 0, None)),
            e5_tcwv=column("e5_tcwv"),
            e5_ws=column("e5_ws"),
            e5_sm=column("e5_sm"),
            e5_dpd=column("e5_t") - column("e5_td"),
        )
    return channels


def _context(bundle: DataBundle, mode: str) -> pd.DataFrame:
    """Context features of each day.

    Args:
        bundle: Bundle.
        mode: ``"basic"`` or ``"full"``.

    Returns:
        Frame aligned with ``bundle.daily``.

    Raises:
        ValueError: If the mode is unknown.
    """
    if mode not in CONTEXT_MODES:
        raise ValueError(f"context must be one of {CONTEXT_MODES}, got {mode!r}")
    if mode == "full":
        return build_features(bundle, FeatureOptions())
    basic = FeatureOptions(physics=False, lag_days=0, smoothing=False)
    return build_features(bundle, basic)


def build_sequence_data(
    bundle: DataBundle,
    context: str = "full",
    context_names: tuple[str, ...] | None = None,
    era5: bool = False,
    physics: bool = True,
) -> SequenceData:
    """Lay a bundle on padded hourly grids and index its days.

    Args:
        bundle: Prepared bundle (cleaned inputs; masked targets are NaN).
        context: Context mode.
        context_names: Context columns learned in ``fit`` (validation and test data are aligned
            on them; missing ones are NaN); None keeps the columns of this bundle.
        era5: Add the ERA5 channels (attached from the external folder if missing, DEC-062).
        physics: Keep the physics channels (False for the ablation of the code kit).

    Returns:
        The sequence data.
    """
    if era5:
        bundle = ensure_era5(bundle)
    names = list(channel_names(era5, physics))
    hourly = bundle.hourly.sort_values([STATION_COLUMN, HOUR_START_COLUMN])
    channels = _hourly_channels(hourly, era5).set_index(
        pd.MultiIndex.from_arrays(
            [hourly[STATION_COLUMN].to_numpy(), hourly[HOUR_START_COLUMN].to_numpy()]
        )
    )
    channels[HOURLY_TARGET] = hourly[HOURLY_TARGET].to_numpy(dtype=float)
    daily = bundle.daily.reset_index(drop=True)
    value_parts, target_parts, time_parts = [], [], []
    day_end = np.full(len(daily), -1, dtype=np.int64)
    offset = 0
    for station in sorted(daily[STATION_COLUMN].unique()):
        days = daily.loc[daily[STATION_COLUMN] == station, DATE_COLUMN]
        start = days.min() - pd.Timedelta(hours=MAX_WINDOW_HOURS)
        end = days.max() + pd.Timedelta(hours=23 + MAX_LOOKAHEAD_HOURS)
        grid_index = pd.date_range(start, end, freq="h")
        station_rows = (
            channels.loc[station] if station in channels.index.get_level_values(0) else None
        )
        frame = (
            station_rows.reindex(grid_index)
            if station_rows is not None
            else pd.DataFrame(index=grid_index, columns=[*names, HOURLY_TARGET])
        )
        value_parts.append(frame[names].to_numpy(dtype=np.float32))
        target_parts.append(frame[HOURLY_TARGET].to_numpy(dtype=np.float32))
        heure = grid_index.hour.to_numpy() + 1
        angle = 2 * np.pi * heure / HOURS_PER_DAY
        rg = frame["rg"].to_numpy(dtype=float)
        clock_night = (heure >= NIGHT_START_HOUR) | (heure <= NIGHT_END_HOUR)
        night = np.where(np.isnan(rg), clock_night, rg <= 0)
        time_parts.append(np.c_[np.sin(angle), np.cos(angle), night].astype(np.float32))
        position = ((days - start) / pd.Timedelta(hours=1)).to_numpy().astype(np.int64)
        day_end[days.index.to_numpy()] = offset + position + HOURS_PER_DAY - 1
        offset += len(grid_index)
    context_frame = _context(bundle, context)
    if context_names is not None:
        context_frame = context_frame.reindex(columns=list(context_names))
    return SequenceData(
        values=np.concatenate(value_parts),
        time=np.concatenate(time_parts),
        hourly_target=np.concatenate(target_parts),
        day_end=day_end,
        daily_target=daily[DAILY_TARGET].to_numpy(dtype=np.float32),
        context=context_frame.to_numpy(dtype=np.float32),
        context_names=tuple(context_frame.columns),
    )


def window_indices(day_end: np.ndarray, window_hours: int, lookahead_hours: int = 0) -> np.ndarray:
    """Grid indices of the windows of some days.

    The window is ``window_hours`` before day D, the 24 hours of D, then ``lookahead_hours``
    of D+1. Only **inputs** are read through these indices (targets come from the 24 hours of
    D); every station grid is padded at both ends, so a window never reads another station, and
    hours outside the station's data are NaN (masked).

    Args:
        day_end: Grid index of the last hour of each day.
        window_hours: Look-back before the day (≤ :data:`MAX_WINDOW_HOURS`).
        lookahead_hours: Look-ahead after the day (≤ :data:`MAX_LOOKAHEAD_HOURS`).

    Returns:
        ``[n_days, window_hours + 24 + lookahead_hours]`` indices, oldest hour first; the day
        occupies positions ``window_hours`` to ``window_hours + 23``.

    Raises:
        ValueError: If the look-back or look-ahead exceeds the grid padding.
    """
    if not 0 <= window_hours <= MAX_WINDOW_HOURS:
        raise ValueError(f"window_hours must be in [0, {MAX_WINDOW_HOURS}], got {window_hours}")
    if not 0 <= lookahead_hours <= MAX_LOOKAHEAD_HOURS:
        raise ValueError(
            f"lookahead_hours must be in [0, {MAX_LOOKAHEAD_HOURS}], got {lookahead_hours}"
        )
    offsets = np.arange(1 - window_hours - HOURS_PER_DAY, lookahead_hours + 1)
    return day_end[:, None] + offsets[None, :]


@dataclass(frozen=True)
class Normaliser:
    """Standardisation learned on training data only (D-normalisation).

    Attributes:
        value_mean: Mean of each value channel.
        value_std: Standard deviation of each value channel.
        context_median: Median of each context column (imputation).
        context_mean: Mean of each context column after imputation.
        context_std: Standard deviation of each context column after imputation.
    """

    value_mean: np.ndarray
    value_std: np.ndarray
    context_median: np.ndarray
    context_mean: np.ndarray
    context_std: np.ndarray


def fit_normaliser(data: SequenceData) -> Normaliser:
    """Learn the standardisation of the training sequences.

    Args:
        data: Training sequence data.

    Returns:
        The normaliser (all-NaN columns get mean 0, std 1).
    """
    value_mean = np.nan_to_num(np.nanmean(data.values, axis=0))
    value_std = np.nan_to_num(np.nanstd(data.values, axis=0), nan=1.0)
    median = np.nan_to_num(np.nanmedian(data.context, axis=0))
    filled = np.where(np.isnan(data.context), median, data.context)
    return Normaliser(
        value_mean=value_mean.astype(np.float32),
        value_std=np.maximum(value_std, MIN_STD).astype(np.float32),
        context_median=median.astype(np.float32),
        context_mean=filled.mean(axis=0).astype(np.float32),
        context_std=np.maximum(filled.std(axis=0), MIN_STD).astype(np.float32),
    )


def normalised_inputs(data: SequenceData, normaliser: Normaliser) -> tuple[np.ndarray, np.ndarray]:
    """Model-ready grid and context: standardised values, NaN → 0 plus masks, time channels.

    Args:
        data: Sequence data.
        normaliser: Learned standardisation.

    Returns:
        ``(grid, context)``: ``[n_hours, 2 × values + time]`` and ``[n_days, n_context]``,
        float32.
    """
    missing = np.isnan(data.values)
    values = (data.values - normaliser.value_mean) / normaliser.value_std
    grid = np.concatenate(
        [np.where(missing, 0.0, values), missing.astype(np.float32), data.time], axis=1
    ).astype(np.float32)
    context = np.where(np.isnan(data.context), normaliser.context_median, data.context)
    context = (context - normaliser.context_mean) / normaliser.context_std
    return grid, context.astype(np.float32)
