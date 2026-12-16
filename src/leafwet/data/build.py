"""Configurable daily feature table of our modelling track (D-feature-set, DEC-044, DEC-054).

:func:`build_features` assembles, one row per row of ``bundle.daily``:

* the raw daily inputs (and the ``post_2018`` regime column when the data options add it);
* ``site``: latitude, longitude, altitude;
* ``physics``: hourly-derived physics features of the civil day (``hourly_to_daily`` with the
  20-valid-hours rule of D-coverage) and radiative cooling ``tn − i1n``;
* ``calendar``: day of year (sine, cosine) and astronomical day length;
* ``lag_days``: lags D−1 … D−k of ``u9``, ``um``, ``rr`` (and ``rain_hours`` with physics),
  never across gaps (DEC-012);
* ``smoothing``: exponentially smoothed previous days of ``rr``, ``um``, ``u9`` (``ewm_alpha``);
* ``night_windows``: physically aligned nights (D-day-boundary): the previous night (sunset of
  D−1 → sunrise of D + 4 h) and the next night (sunset of D → 24 h of D), with astronomical
  limits (solar noon ≈ 12 − longitude / 15 h UTC ± day length / 2; overseas stations, whose clock
  is local, use 12 h) or fixed clock limits (18 h → 12 h, 18 h → 24 h);
* ``extra_physics``: ``tx − tn``, ``ux − un`` and the clearness index ``rg`` / extraterrestrial
  radiation;
* ``era5``: daily aggregates of the ERA5 reanalysis at the station (external source, DEC-062;
  :func:`~leafwet.data.era5.era5_daily_features`).

Every feature is a deterministic function of the inputs of the station (nothing is learned, no
target is read), so the same call serves ``fit`` and ``predict``; :mod:`leafwet.data.cache`
stores the tables on disk.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd

from leafwet.config import ConfigError, from_dict
from leafwet.data.bundle import DataBundle
from leafwet.data.calendar import lag_by_date
from leafwet.data.constants import DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN, STATION_COLUMN
from leafwet.data.engineered import (
    CALM_WIND_MS,
    DAYS_PER_YEAR,
    KMH_PER_MS,
    LONG_RUN_THRESHOLD,
    day_length,
    dew_point,
    hourly_to_daily,
    smoothed_previous_days,
)
from leafwet.data.era5 import era5_daily_features
from leafwet.data.features import STATION_FEATURES, daily_features

MIN_VALID_HOURS = 20
"""Valid hours of each input a day needs for its hourly-derived features (D-coverage)."""

LAGGED_COLUMNS = ("u9", "um", "rr", "rain_hours")
"""Daily inputs (and physics feature) lagged by ``lag_days`` (D-window)."""

SMOOTHED_COLUMNS = ("rr", "um", "u9")
"""Daily inputs whose previous days are exponentially smoothed (D-window)."""

MAX_LAG_DAYS = 3
"""Deepest lag allowed (D-window: nothing beyond 3 days)."""

NIGHT_WINDOW_MODES = ("none", "astronomical", "fixed")
"""Accepted values of ``night_windows``."""

DRYING_HOURS = 4.0
"""Hours after sunrise kept in the previous-night window (morning drying)."""

FIXED_SUNSET = 18.0
"""Evening limit of the fixed clock windows (hour of the day)."""

FIXED_MORNING_END = 12.0
"""Morning limit of the fixed previous-night window (hour of the day)."""

SOLAR_NOON = 12.0
"""Solar noon at longitude 0 (hours, UTC), and the noon used for local-clock stations."""

DEGREES_PER_HOUR = 15.0
"""Longitude degrees per hour of solar time."""

LOCAL_CLOCK_PREFIX = "97"
"""Station-id prefix of the overseas stations, whose hourly clock is local (DATA_DICTIONARY)."""

MIN_WINDOW_COVERAGE = MIN_VALID_HOURS / 24
"""Share of a window's hours an input must cover for the window feature to be computed."""

SOLAR_CONSTANT = 0.0820
"""Solar constant (MJ m⁻² min⁻¹), FAO-56 equation 21."""

MJ_M2_TO_J_CM2 = 100.0
"""1 MJ/m² = 100 J/cm² (unit of ``rg``)."""

MINUTES_PER_DAY = 24 * 60
"""Minutes in a day."""

WINDOW_PREFIXES = ("prevnight", "nextnight")
"""Name prefixes of the previous-night and next-night features."""


@dataclass(frozen=True)
class FeatureOptions:
    """Options of :func:`build_features` (``params.features`` of a model config).

    Attributes:
        physics: Hourly-derived physics features and radiative cooling.
        calendar: Day of year (sine, cosine) and day length.
        site: Latitude, longitude, altitude.
        lag_days: Number of previous days lagged (0–3).
        smoothing: Exponentially smoothed previous days.
        ewm_alpha: Smoothing factor in (0, 1]; larger = shorter memory.
        night_windows: ``"none"``, ``"astronomical"`` or ``"fixed"``.
        extra_physics: ``tx − tn``, ``ux − un`` and the clearness index.
        lead_days: 0 or 1 — add the **next** day's inputs (``u9``, ``um``, ``rr``,
            ``rain_hours``) and, with night windows, the previous-night features of D+1, i.e.
            the whole night D→D+1 that ends the wet spells of D (DEC-061). Inputs only; the test
            provides every input of its years, so this is nowcasting, not forecasting.
        era5: Daily ERA5 aggregates (cloud cover, low cloud, boundary layer, water vapour, wind,
            soil moisture, dew-point depression) read from the external folder (DEC-062).
    """

    physics: bool = True
    calendar: bool = True
    site: bool = True
    lag_days: int = 2
    smoothing: bool = True
    ewm_alpha: float = 0.5
    night_windows: str = "none"
    extra_physics: bool = False
    lead_days: int = 0
    era5: bool = False

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | None) -> Self:
        """Read and validate the options of a model's ``params.features``.

        Args:
            params: The ``features`` mapping (None or empty gives the defaults).

        Returns:
            The options.

        Raises:
            ConfigError: If a key is unknown, a type is wrong or a value is out of range.
        """
        options = from_dict(cls, dict(params or {}))
        if options.lead_days not in (0, 1):
            raise ConfigError("features.lead_days must be 0 or 1")
        if not 0 <= options.lag_days <= MAX_LAG_DAYS:
            raise ConfigError(f"features.lag_days must be in [0, {MAX_LAG_DAYS}]")
        if not 0 < options.ewm_alpha <= 1:
            raise ConfigError("features.ewm_alpha must be in (0, 1]")
        if options.night_windows not in NIGHT_WINDOW_MODES:
            raise ConfigError(f"features.night_windows must be one of {NIGHT_WINDOW_MODES}")
        return options


def _window_limits(
    hourly: pd.DataFrame, stations: pd.DataFrame, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Sunrise and sunset (hours of the civil day, station clock) of each hourly row's day.

    Args:
        hourly: Hourly frame.
        stations: Station frame (latitude, longitude).
        mode: ``"astronomical"`` or ``"fixed"``.

    Returns:
        ``(sunrise, sunset)`` arrays aligned with ``hourly``.
    """
    if mode == "fixed":
        sunrise = np.full(len(hourly), FIXED_MORNING_END - DRYING_HOURS)
        return sunrise, np.full(len(hourly), FIXED_SUNSET)
    coords = stations.set_index(STATION_COLUMN)
    station = hourly[STATION_COLUMN]
    latitude = station.map(coords["latitude"]).to_numpy(dtype=float)
    longitude = station.map(coords["longitude"]).to_numpy(dtype=float)
    local = station.str.startswith(LOCAL_CLOCK_PREFIX).to_numpy()
    noon = np.where(local, SOLAR_NOON, SOLAR_NOON - longitude / DEGREES_PER_HOUR)
    half_day = day_length(latitude, hourly[DATE_COLUMN].dt.day_of_year.to_numpy()) / 2
    return noon - half_day, noon + half_day


def _window_table(frame: pd.DataFrame, prefix: str, hours_expected: pd.Series) -> pd.DataFrame:
    """Aggregate the hours of one kind of window into its daily features.

    Args:
        frame: One row per hour in a window: ``station_id``, ``day`` (the day D the window
            belongs to), ``hour_start``, ``t``, ``u``, ``dpd``, ``rr``, ``wind``.
        prefix: ``"prevnight"`` or ``"nextnight"``.
        hours_expected: Expected number of hours of the window, indexed like the result.

    Returns:
        One row per (station, day): humid hours, mean dew-point depression, rain, calm hours and
        cooling (temperature at the window start minus its minimum), NaN when an input covers
        less than :data:`MIN_WINDOW_COVERAGE` of the window.
    """
    frame = frame.sort_values([STATION_COLUMN, "day", HOUR_START_COLUMN])
    grouped = frame.groupby([STATION_COLUMN, "day"])
    table = pd.DataFrame(
        {
            f"{prefix}_rh90_hours": grouped["humid"].sum(),
            f"{prefix}_dpd_mean": grouped["dpd"].mean(),
            f"{prefix}_rain": grouped["rr"].sum(min_count=1),
            f"{prefix}_calm_hours": grouped["calm"].sum(),
            f"{prefix}_cooling": grouped["t"].first() - grouped["t"].min(),
        }
    )
    counts = grouped[["t", "u", "rr", "wind"]].count()
    needed = hours_expected.reindex(table.index) * MIN_WINDOW_COVERAGE
    inputs = {
        "rh90_hours": ("u",),
        "dpd_mean": ("t", "u"),
        "rain": ("rr",),
        "calm_hours": ("wind",),
        "cooling": ("t",),
    }
    for name, columns in inputs.items():
        enough = (counts[list(columns)].ge(needed, axis=0)).all(axis=1)
        table[f"{prefix}_{name}"] = table[f"{prefix}_{name}"].where(enough)
    return table


def night_window_features(bundle: DataBundle, mode: str) -> pd.DataFrame:
    """Previous-night and next-night features of each station-day (D-day-boundary).

    An hour starting at ``τ`` hours into its civil day ``C`` belongs to the previous night of
    ``C`` if ``τ`` < sunrise(C) + 4 h, to the previous night of ``C + 1`` and to the next night
    of ``C`` if ``τ`` ≥ sunset(C). A window whose day D−1 is missing (gap, first day of a year
    block) is incomplete and its features are NaN.

    Args:
        bundle: Bundle (cleaned inputs).
        mode: ``"astronomical"`` or ``"fixed"``.

    Returns:
        Frame aligned with ``bundle.daily`` (fresh index), 10 columns.
    """
    hourly = bundle.hourly
    sunrise, sunset = _window_limits(hourly, bundle.stations, mode)
    tau = (hourly[HOUR_COLUMN].to_numpy() - 1).astype(float)
    t = hourly["t"].to_numpy(dtype=float)
    u = hourly["u"].to_numpy(dtype=float)
    wind = hourly["vt"].to_numpy(dtype=float) / KMH_PER_MS
    base = pd.DataFrame(
        {
            STATION_COLUMN: hourly[STATION_COLUMN].to_numpy(),
            HOUR_START_COLUMN: hourly[HOUR_START_COLUMN].to_numpy(),
            "t": t,
            "u": u,
            "dpd": t - dew_point(t, u),
            "rr": hourly["rr"].to_numpy(dtype=float),
            "wind": wind,
            "humid": u >= LONG_RUN_THRESHOLD,
            "calm": wind < CALM_WIND_MS,
        }
    )
    civil_day = hourly[DATE_COLUMN].to_numpy()
    morning = tau < sunrise + DRYING_HOURS
    evening = tau >= sunset
    previous = pd.concat(
        [
            base[morning].assign(day=civil_day[morning]),
            base[evening].assign(day=civil_day[evening] + np.timedelta64(1, "D")),
        ]
    )
    following = base[evening].assign(day=civil_day[evening])
    day_info = pd.DataFrame(
        {
            STATION_COLUMN: hourly[STATION_COLUMN].to_numpy(),
            "day": civil_day,
            "sunrise": sunrise,
            "sunset": sunset,
        }
    ).drop_duplicates([STATION_COLUMN, "day"])
    day_info = day_info.set_index([STATION_COLUMN, "day"])
    evening_hours = 24 - np.ceil(day_info["sunset"])
    morning_hours = np.ceil(day_info["sunrise"] + DRYING_HOURS)
    tables = [
        _window_table(previous, WINDOW_PREFIXES[0], evening_hours + morning_hours),
        _window_table(following, WINDOW_PREFIXES[1], evening_hours),
    ]
    keys = bundle.daily[[STATION_COLUMN, DATE_COLUMN]].rename(columns={DATE_COLUMN: "day"})
    out = keys.reset_index(drop=True)
    for table in tables:
        out = out.merge(table.reset_index(), on=[STATION_COLUMN, "day"], how="left")
    return out.drop(columns=[STATION_COLUMN, "day"])


def extraterrestrial_radiation(latitude: np.ndarray, day_of_year: np.ndarray) -> np.ndarray:
    """Daily extraterrestrial radiation (FAO-56 equation 21), in J/cm² like ``rg``.

    Args:
        latitude: Latitude (degrees).
        day_of_year: Day of year (1–366).

    Returns:
        Radiation at the top of the atmosphere over the day (J/cm²).
    """
    phi = np.radians(np.asarray(latitude, dtype=float))
    angle = 2 * np.pi * np.asarray(day_of_year, dtype=float) / 365
    inverse_distance = 1 + 0.033 * np.cos(angle)
    declination = 0.409 * np.sin(angle - 1.39)
    sunset_angle = np.arccos(np.clip(-np.tan(phi) * np.tan(declination), -1.0, 1.0))
    radiation = (
        MINUTES_PER_DAY
        / math.pi
        * SOLAR_CONSTANT
        * inverse_distance
        * (
            sunset_angle * np.sin(phi) * np.sin(declination)
            + np.cos(phi) * np.cos(declination) * np.sin(sunset_angle)
        )
    )
    return radiation * MJ_M2_TO_J_CM2


def _extra_physics(daily: pd.DataFrame, latitude: np.ndarray) -> pd.DataFrame:
    """Temperature range, humidity range and clearness index (D-features item 3).

    Args:
        daily: Daily frame (fresh index).
        latitude: Latitude of each row.

    Returns:
        ``tx_minus_tn``, ``ux_minus_un``, ``clearness`` (NaN when an input is missing).
    """
    radiation = extraterrestrial_radiation(latitude, daily[DATE_COLUMN].dt.day_of_year.to_numpy())
    out = pd.DataFrame(index=daily.index)
    out["tx_minus_tn"] = daily["tx"] - daily["tn"] if {"tx", "tn"} <= set(daily) else np.nan
    out["ux_minus_un"] = daily["ux"] - daily["un"] if {"ux", "un"} <= set(daily) else np.nan
    rg = daily["rg"] if "rg" in daily else pd.Series(np.nan, index=daily.index)
    out["clearness"] = rg / np.where(radiation > 0, radiation, np.nan)
    return out


def _next_day(
    source: pd.DataFrame, columns: list[str], nights: pd.DataFrame | None
) -> pd.DataFrame:
    """Inputs of the next day D+1 for each day D (NaN when D+1 is absent).

    Args:
        source: ``station_id``, ``date`` and the daily columns to lead (aligned with the days).
        columns: Daily columns to lead.
        nights: Night-window features aligned with ``source`` (their previous-night features of
            D+1 describe the night D→D+1), or None.

    Returns:
        Frame aligned with ``source`` (fresh index), columns ``<name>_lead1``.
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    frame = source[keys + columns].reset_index(drop=True)
    if nights is not None:
        previous = [c for c in nights.columns if c.startswith(WINDOW_PREFIXES[0])]
        frame = pd.concat([frame, nights[previous].reset_index(drop=True)], axis=1)
    values = [c for c in frame.columns if c not in keys]
    later = frame.assign(**{DATE_COLUMN: frame[DATE_COLUMN] - pd.Timedelta(days=1)})
    later = later.rename(columns={c: f"{c}_lead1" for c in values})
    merged = frame[keys].merge(later, on=keys, how="left", validate="one_to_one")
    return merged.drop(columns=keys)


def build_features(bundle: DataBundle, options: FeatureOptions) -> pd.DataFrame:
    """Daily feature table of a bundle.

    Args:
        bundle: Prepared bundle (cleaned inputs; targets are never read).
        options: Feature options.

    Returns:
        Feature frame aligned with ``bundle.daily`` (same order, fresh index); column order is
        stable for a given set of options.
    """
    daily = bundle.daily.reset_index(drop=True)
    parts = [daily_features(bundle)]
    if not options.site:
        parts[0] = parts[0].drop(columns=list(STATION_FEATURES))
    keys = [STATION_COLUMN, DATE_COLUMN]
    latitude = (
        daily[STATION_COLUMN]
        .map(bundle.stations.set_index(STATION_COLUMN)["latitude"])
        .to_numpy(dtype=float)
    )
    lag_source = daily[keys + [c for c in LAGGED_COLUMNS if c in daily]]
    if options.physics:
        hourly = hourly_to_daily(bundle.hourly, min_valid_hours=MIN_VALID_HOURS)
        physics = daily[keys].merge(hourly, on=keys, how="left", validate="1:1").drop(columns=keys)
        physics["rad_cooling"] = (daily["tn"] - daily["i1n"]).to_numpy()
        parts.append(physics)
        lag_source = lag_source.assign(rain_hours=physics["rain_hours"].to_numpy())
    if options.calendar:
        day_of_year = daily[DATE_COLUMN].dt.day_of_year.to_numpy()
        angle = 2 * np.pi * day_of_year / DAYS_PER_YEAR
        parts.append(
            pd.DataFrame(
                {
                    "doy_sin": np.sin(angle),
                    "doy_cos": np.cos(angle),
                    "day_length": day_length(latitude, day_of_year),
                }
            )
        )
    lagged = [c for c in LAGGED_COLUMNS if c in lag_source]
    for days in range(1, options.lag_days + 1):
        parts.append(lag_by_date(lag_source, lagged, days=days).reset_index(drop=True))
    if options.smoothing:
        columns = tuple(c for c in SMOOTHED_COLUMNS if c in daily)
        parts.append(smoothed_previous_days(daily, columns, options.ewm_alpha))
    nights = None
    if options.night_windows != "none":
        nights = night_window_features(bundle, options.night_windows)
        parts.append(nights)
    if options.lead_days:
        parts.append(_next_day(lag_source, lagged, nights))
    if options.extra_physics:
        parts.append(_extra_physics(daily, latitude))
    if options.era5:
        parts.append(era5_daily_features(bundle))
    return pd.concat([part.reset_index(drop=True) for part in parts], axis=1)
