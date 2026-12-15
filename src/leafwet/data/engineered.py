"""Candidate physics-informed features (PROJECT_DEFINITION §6.2), one row per station-day.

These are **candidates**: the EDA (step 14–16) measures their value and decides which ones the
models use (D-features). Everything is computed from the inputs of the day itself (and, for the
lags and smoothed values, of the previous days inside contiguous blocks), never from the target,
and nothing is learned, so the same function serves training and prediction.

Hourly-derived quantities (per hour, then aggregated per day):

* dew point ``Td`` (Magnus) and dew-point depression ``T − Td``;
* vapour-pressure deficit (Tetens);
* night = hour without global radiation (``rg == 0``; clock fallback 21:00–06:00 if ``rg`` is
  missing), which adapts to season and latitude;
* humid hours (RH ≥ 90 / 95 %, night and day), longest humid run, rain hours, hours since the
  last rain, calm night hours, dew-favourable hours (night, ``T − Td`` < 1 °C, wind < 1 m/s).

Daily quantities: radiative cooling ``tn − i1n``, day of year (sin, cos), astronomical day
length, previous-day values and exponentially smoothed previous days of rain and humidity.

Units (checked in EDA step 1): hourly ``t`` °C, ``u`` %, ``rr`` mm, ``rg`` J/cm²; hourly wind
``vt`` is assumed in km/h (hourly mean ≈ 3.6 × daily ``v`` in m/s).
"""

import numpy as np
import pandas as pd

from leafwet.data.bundle import DataBundle
from leafwet.data.calendar import lag_by_date
from leafwet.data.constants import DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN, STATION_COLUMN

MAGNUS_A = 17.62
"""Magnus coefficient a (dimensionless), Sonntag 1990, valid −45…60 °C."""

MAGNUS_B = 243.12
"""Magnus coefficient b (°C)."""

TETENS_E0 = 0.6108
"""Saturation vapour pressure at 0 °C (kPa), Tetens/FAO-56."""

TETENS_A = 17.27
"""Tetens coefficient a."""

TETENS_B = 237.3
"""Tetens coefficient b (°C)."""

MIN_RH = 1.0
"""Lower clip of relative humidity before taking its logarithm (%)."""

MAX_RH = 100.0
"""Upper clip of relative humidity (%)."""

HUMID_THRESHOLDS = (90.0, 95.0)
"""Relative-humidity thresholds of the humid-hour counts (%)."""

LONG_RUN_THRESHOLD = 90.0
"""Relative humidity defining a humid hour for the longest run (%)."""

NIGHT_MAX_RG = 0.0
"""Hourly global radiation at or below which an hour is night (J/cm²)."""

NIGHT_START_HOUR = 21
"""Clock fallback for night when ``rg`` is missing: ``heure`` ≥ this…"""

NIGHT_END_HOUR = 6
"""…or ``heure`` ≤ this."""

KMH_PER_MS = 3.6
"""km/h in one m/s."""

CALM_WIND_MS = 1.5
"""Wind speed below which an hour is calm (m/s)."""

DEW_WIND_MS = 1.0
"""Wind speed below which dew can form (m/s)."""

DEW_MAX_DEPRESSION = 1.0
"""Dew-point depression below which dew is likely (°C)."""

DEFAULT_ALPHA = 0.5
"""Default smoothing factor of the exponentially smoothed previous days."""

SMOOTHED_COLUMNS = ("rr", "um", "u9")
"""Daily inputs whose previous days are lagged and smoothed."""

DAYS_PER_YEAR = 365.25
"""Mean year length used by the day-of-year encoding."""

HOURS_PER_DAY = 24.0
"""Hours in a day."""

HOURLY_FEATURES = (
    "n_hours",
    "td_mean",
    "dpd_min",
    "dpd_night_mean",
    "rh90_hours_night",
    "rh90_hours_day",
    "rh95_hours_night",
    "rh95_hours_day",
    "rh90_longest_run",
    "rain_hours",
    "hours_since_rain",
    "calm_night_hours",
    "vpd_mean",
    "vpd_min",
    "dew_fav_hours",
    "night_hours",
)
"""Daily features aggregated from the hourly inputs."""

DAILY_FEATURES = ("rad_cooling", "doy_sin", "doy_cos", "day_length")
"""Features computed from the daily inputs and the calendar."""

FEATURE_INPUTS: dict[str, tuple[str, ...]] = {
    "td_mean": ("t", "u"),
    "dpd_min": ("t", "u"),
    "dpd_night_mean": ("t", "u"),
    "rh90_hours_night": ("u",),
    "rh90_hours_day": ("u",),
    "rh95_hours_night": ("u",),
    "rh95_hours_day": ("u",),
    "rh90_longest_run": ("u",),
    "rain_hours": ("rr",),
    "hours_since_rain": ("rr",),
    "calm_night_hours": ("vt",),
    "vpd_mean": ("t", "u"),
    "vpd_min": ("t", "u"),
    "dew_fav_hours": ("t", "u", "vt"),
    "night_hours": ("rg",),
}
"""Hourly inputs each hourly-derived feature depends on (for the valid-hours rule, D-coverage)."""


def dew_point(temperature: np.ndarray, humidity: np.ndarray) -> np.ndarray:
    """Dew point with the Magnus formula.

    Args:
        temperature: Air temperature (°C).
        humidity: Relative humidity (%), clipped to [1, 100].

    Returns:
        Dew point (°C); NaN where an input is NaN.
    """
    rh = np.clip(np.asarray(humidity, dtype=float), MIN_RH, MAX_RH)
    t = np.asarray(temperature, dtype=float)
    gamma = np.log(rh / MAX_RH) + MAGNUS_A * t / (MAGNUS_B + t)
    return MAGNUS_B * gamma / (MAGNUS_A - gamma)


def vapour_pressure_deficit(temperature: np.ndarray, humidity: np.ndarray) -> np.ndarray:
    """Vapour-pressure deficit with the Tetens formula.

    Args:
        temperature: Air temperature (°C).
        humidity: Relative humidity (%), clipped to [0, 100].

    Returns:
        VPD (kPa), ≥ 0.
    """
    t = np.asarray(temperature, dtype=float)
    saturation = TETENS_E0 * np.exp(TETENS_A * t / (t + TETENS_B))
    rh = np.clip(np.asarray(humidity, dtype=float), 0.0, MAX_RH)
    return saturation * (1.0 - rh / MAX_RH)


def day_length(latitude: np.ndarray, day_of_year: np.ndarray) -> np.ndarray:
    """Astronomical day length (FAO-56 equations 24–25, 34).

    Args:
        latitude: Latitude (degrees).
        day_of_year: Day of year (1–366).

    Returns:
        Hours of daylight.
    """
    phi = np.radians(np.asarray(latitude, dtype=float))
    declination = 0.409 * np.sin(2 * np.pi * np.asarray(day_of_year) / 365 - 1.39)
    cos_sunset = np.clip(-np.tan(phi) * np.tan(declination), -1.0, 1.0)
    return HOURS_PER_DAY / np.pi * np.arccos(cos_sunset)


def _day_keys(hourly: pd.DataFrame) -> np.ndarray:
    """Index of the station-day of each hourly row (hourly rows sorted by station and time).

    Args:
        hourly: Hourly frame sorted by station, date and hour.

    Returns:
        Integer key, increasing, one value per station-day.
    """
    station = hourly[STATION_COLUMN].to_numpy()
    date = hourly[DATE_COLUMN].to_numpy()
    new_day = np.ones(len(hourly), dtype=bool)
    new_day[1:] = (station[1:] != station[:-1]) | (date[1:] != date[:-1])
    return np.cumsum(new_day) - 1


def _longest_run(flag: np.ndarray, day_key: np.ndarray) -> np.ndarray:
    """Longest run of consecutive True hours inside each day.

    Args:
        flag: Boolean per hour.
        day_key: Station-day key per hour (from :func:`_day_keys`).

    Returns:
        One value per station-day key.
    """
    change = np.ones(len(flag), dtype=bool)
    change[1:] = (flag[1:] != flag[:-1]) | (day_key[1:] != day_key[:-1])
    run_id = np.cumsum(change)
    runs = pd.DataFrame({"run": run_id, "flag": flag, "day": day_key})
    lengths = runs.groupby("run").agg(day=("day", "first"), length=("flag", "sum"))
    longest = lengths.groupby("day")["length"].max()
    return longest.reindex(np.arange(day_key.max() + 1), fill_value=0).to_numpy()


def _hours_since_rain(hourly: pd.DataFrame, rain: np.ndarray) -> np.ndarray:
    """Hours since the last rainy hour, inside contiguous hourly blocks of a station.

    A gap in the hourly series (missing hours, missing years) starts a new block, so the value is
    NaN until the first rain of the block (no look-back across gaps, DEC-012).

    Args:
        hourly: Hourly frame sorted by station and time.
        rain: Boolean per hour.

    Returns:
        Hours since the last rain at each hour (0 during a rainy hour).
    """
    start = hourly[HOUR_START_COLUMN]
    station = hourly[STATION_COLUMN].to_numpy()
    step = start.diff().to_numpy()
    new_block = np.ones(len(hourly), dtype=bool)
    new_block[1:] = (station[1:] != station[:-1]) | (step[1:] != np.timedelta64(1, "h"))
    block = np.cumsum(new_block)
    last_rain = start.where(rain).groupby(block).ffill()
    return ((start - last_rain) / pd.Timedelta(hours=1)).to_numpy()


def hourly_to_daily(hourly: pd.DataFrame, min_valid_hours: int | None = None) -> pd.DataFrame:
    """Aggregate the hourly inputs into the daily features of :data:`HOURLY_FEATURES`.

    Args:
        hourly: Hourly frame with ``station_id``, ``date``, ``heure``, ``hour_start``, ``t``,
            ``u``, ``rr``, ``rg``, ``vt``, sorted by station and time.
        min_valid_hours: If given (D-coverage: 20), a feature becomes NaN on a day with fewer
            valid hours than this for any of the inputs it uses (:data:`FEATURE_INPUTS`),
            instead of being computed on the hours present. None keeps every day (EDA).

    Returns:
        One row per station-day present in ``hourly``.
    """
    temperature = hourly["t"].to_numpy(dtype=float)
    humidity = hourly["u"].to_numpy(dtype=float)
    wind_ms = hourly["vt"].to_numpy(dtype=float) / KMH_PER_MS
    rg = hourly["rg"].to_numpy(dtype=float)
    clock = hourly[HOUR_COLUMN].to_numpy()
    night = np.where(
        np.isnan(rg), (clock >= NIGHT_START_HOUR) | (clock <= NIGHT_END_HOUR), rg <= NIGHT_MAX_RG
    )
    td = dew_point(temperature, humidity)
    dpd = temperature - td
    vpd = vapour_pressure_deficit(temperature, humidity)
    rain = np.nan_to_num(hourly["rr"].to_numpy(dtype=float)) > 0
    known_rh = ~np.isnan(humidity)
    day_key = _day_keys(hourly)
    frame = pd.DataFrame(
        {
            "day": day_key,
            "valid": ~np.isnan(temperature) & known_rh,
            "td": td,
            "dpd": dpd,
            "dpd_night": np.where(night, dpd, np.nan),
            "vpd": vpd,
            "night": night,
            "rain": rain,
            "calm_night": night & (wind_ms < CALM_WIND_MS),
            "dew_fav": night & (dpd < DEW_MAX_DEPRESSION) & (wind_ms < DEW_WIND_MS),
        }
    )
    for threshold in HUMID_THRESHOLDS:
        humid = known_rh & (humidity >= threshold)
        frame[f"rh{threshold:.0f}_night"] = humid & night
        frame[f"rh{threshold:.0f}_day"] = humid & ~night
    grouped = frame.groupby("day")
    daily = pd.DataFrame(
        {
            "n_hours": grouped["valid"].sum(),
            "td_mean": grouped["td"].mean(),
            "dpd_min": grouped["dpd"].min(),
            "dpd_night_mean": grouped["dpd_night"].mean(),
            "rh90_hours_night": grouped["rh90_night"].sum(),
            "rh90_hours_day": grouped["rh90_day"].sum(),
            "rh95_hours_night": grouped["rh95_night"].sum(),
            "rh95_hours_day": grouped["rh95_day"].sum(),
            "rain_hours": grouped["rain"].sum(),
            "calm_night_hours": grouped["calm_night"].sum(),
            "vpd_mean": grouped["vpd"].mean(),
            "vpd_min": grouped["vpd"].min(),
            "dew_fav_hours": grouped["dew_fav"].sum(),
            "night_hours": grouped["night"].sum(),
        }
    )
    humid_long = known_rh & (humidity >= LONG_RUN_THRESHOLD)
    daily["rh90_longest_run"] = _longest_run(humid_long, day_key)
    since_rain = _hours_since_rain(hourly, rain)
    is_last_hour = np.ones(len(hourly), dtype=bool)
    is_last_hour[:-1] = day_key[1:] != day_key[:-1]
    daily["hours_since_rain"] = since_rain[is_last_hour]
    if min_valid_hours is not None:
        valid_hours = (
            pd.DataFrame(
                {
                    column: hourly[column].notna().to_numpy()
                    for column in ("t", "u", "rr", "rg", "vt")
                }
            )
            .groupby(day_key)
            .sum()
        )
        for feature, inputs in FEATURE_INPUTS.items():
            enough = (valid_hours[list(inputs)] >= min_valid_hours).all(axis=1).to_numpy()
            daily[feature] = daily[feature].where(enough)
    first_rows = hourly.loc[np.r_[True, day_key[1:] != day_key[:-1]], [STATION_COLUMN, DATE_COLUMN]]
    daily.insert(0, DATE_COLUMN, first_rows[DATE_COLUMN].to_numpy())
    daily.insert(0, STATION_COLUMN, first_rows[STATION_COLUMN].to_numpy())
    return daily.reset_index(drop=True)[[STATION_COLUMN, DATE_COLUMN, *HOURLY_FEATURES]]


def smoothed_previous_days(
    daily: pd.DataFrame, columns: tuple[str, ...], alpha: float = DEFAULT_ALPHA
) -> pd.DataFrame:
    """Exponentially smoothed value of the previous days, inside contiguous day blocks.

    For day d the value is ``s(d−1)`` with ``s(t) = α x(t) + (1 − α) s(t−1)`` restarted after
    every gap, so it never looks back across missing days or years (DEC-012).

    Args:
        daily: Daily frame with ``station_id``, ``date`` and the columns, one row per
            station-day.
        columns: Columns to smooth.
        alpha: Smoothing factor in (0, 1]; larger = shorter memory.

    Returns:
        Frame aligned with ``daily`` (same index), columns ``<name>_ewm_prev``.

    Raises:
        ValueError: If ``alpha`` is not in (0, 1].
    """
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    ordered = daily.sort_values([STATION_COLUMN, DATE_COLUMN])
    station = ordered[STATION_COLUMN].to_numpy()
    gap = ordered[DATE_COLUMN].diff().to_numpy() != np.timedelta64(1, "D")
    new_block = np.r_[True, (station[1:] != station[:-1]) | gap[1:]]
    block = np.cumsum(new_block)
    result = pd.DataFrame(index=ordered.index)
    for column in columns:
        smoothed = (
            ordered[column]
            .groupby(block)
            .transform(lambda series: series.ewm(alpha=alpha, adjust=False, ignore_na=True).mean())
        )
        result[f"{column}_ewm_prev"] = smoothed.groupby(block).shift(1)
    return result.reindex(daily.index)


def engineered_features(bundle: DataBundle, alpha: float = DEFAULT_ALPHA) -> pd.DataFrame:
    """Every candidate feature, aligned with ``bundle.daily`` (same order, fresh index).

    Args:
        bundle: Guarded data (training) or prediction inputs.
        alpha: Smoothing factor of :func:`smoothed_previous_days`.

    Returns:
        Hourly-derived features (NaN for days without hourly rows), daily physics and calendar
        features, previous-day lags and smoothed previous days.
    """
    daily = bundle.daily.reset_index(drop=True)
    keys = [STATION_COLUMN, DATE_COLUMN]
    out = daily[keys].merge(hourly_to_daily(bundle.hourly), on=keys, how="left", validate="1:1")
    out["rad_cooling"] = daily["tn"] - daily["i1n"]
    day_of_year = daily[DATE_COLUMN].dt.day_of_year.to_numpy()
    angle = 2 * np.pi * day_of_year / DAYS_PER_YEAR
    out["doy_sin"], out["doy_cos"] = np.sin(angle), np.cos(angle)
    latitude = daily[STATION_COLUMN].map(bundle.stations.set_index(STATION_COLUMN)["latitude"])
    out["day_length"] = day_length(latitude.to_numpy(dtype=float), day_of_year)
    columns = [c for c in SMOOTHED_COLUMNS if c in daily]
    lagged = lag_by_date(daily, columns, days=1)
    smoothed = smoothed_previous_days(daily, tuple(columns), alpha)
    return pd.concat([out, lagged, smoothed], axis=1).drop(columns=keys)
