"""Deterministic physical simulator of leaf wetness (family D, DEC-049, DEC-055).

A leaf is a surface holding a thin film of water ``S`` (mm). Every hour:

1. **Surface temperature**: the hourly air temperature at 50 cm without shelter (``i5``) stands
   for the leaf. It is colder than the sheltered air on clear nights (radiative cooling) and
   warmer in the sun, so no radiation model is needed. Where ``i5`` is missing, ``t`` is used.
2. **Vapour flux** (mm/h) between the film and the air, with one formula for both directions::

       flux = k · sqrt(wind) · (a · es(T_leaf) − ea)

   positive = evaporation, negative = condensation (dew). ``k · sqrt(wind)`` is the conductance
   of the laminar boundary layer of a small leaf.
3. **Water balance**: ``dS/dt = rain − flux``, with ``S`` kept in ``[0, capacity]`` (the excess
   drips off).
4. **Wet time**: the fluxes are constant inside the hour, so the part of the hour spent with
   ``S`` above ``wet_film`` is computed exactly.

The film carries over from hour to hour, across midnight, and restarts dry after a gap or an
hour with a missing input (DEC-012). Nothing is learned and the target is never read, so the same
call serves ``fit`` and ``predict``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leafwet.data.constants import DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN, STATION_COLUMN
from leafwet.data.engineered import KMH_PER_MS, MAX_RH, TETENS_A, TETENS_B, TETENS_E0

REQUIRED_INPUTS = ("t", "u", "rr", "vt")
"""Hourly inputs an hour needs to be simulated (``i5`` falls back to ``t``)."""

SURFACE_TEMPERATURE = "i5"
"""Hourly input standing for the leaf temperature (°C, 50 cm above ground, without shelter)."""

MIN_VALID_HOURS = 20
"""Simulated hours a day needs for its features (D-coverage)."""

NOON_HOUR = 12
"""Last ``heure`` of the morning half of the day."""

SIMULATION_FEATURES = (
    "sim_wet_hours",
    "sim_wet_hours_am",
    "sim_wet_hours_pm",
    "sim_dew_mm",
    "sim_start_water",
)
"""Daily features produced by :func:`simulation_features`."""


@dataclass(frozen=True)
class LeafParams:
    """Fixed constants of the simulated leaf.

    Attributes:
        capacity: Largest film the leaf holds (mm).
        wet_film: Film above which the leaf counts as wet (mm).
        conductance: Vapour transfer at 1 m/s (mm h⁻¹ kPa⁻¹): 0.147 · sqrt(wind / width)
            mol m⁻² s⁻¹ (Campbell & Norman 1998) for a 5 cm leaf at 101.3 kPa.
        min_wind: Lowest wind used (m/s): free convection, and the anemometer's starting speed.
        surface_activity: Relative humidity (0–1) in equilibrium with the surface. Below 1, water
            condenses slightly before saturation (dust, salts, air more humid near the leaf than
            in the shelter).
        max_cooling: Largest accepted leaf-to-air cooling (°C); limits sensor errors.
        max_heating: Largest accepted leaf-to-air heating (°C).
    """

    capacity: float = 0.2
    wet_film: float = 0.005
    conductance: float = 0.42
    min_wind: float = 0.1
    surface_activity: float = 0.95
    max_cooling: float = 6.0
    max_heating: float = 15.0

    def __post_init__(self) -> None:
        """Reject constants without physical meaning.

        Raises:
            ValueError: If a constant is out of range.
        """
        if not 0 <= self.wet_film < self.capacity:
            raise ValueError("wet_film must be in [0, capacity)")
        if self.conductance <= 0 or self.min_wind <= 0:
            raise ValueError("conductance and min_wind must be positive")
        if not 0 < self.surface_activity <= 1:
            raise ValueError("surface_activity must be in (0, 1]")
        if self.max_cooling < 0 or self.max_heating < 0:
            raise ValueError("max_cooling and max_heating must be >= 0")


DEFAULT_PARAMS = LeafParams()
"""Default leaf."""


def saturation_pressure(temperature: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure (Tetens).

    Args:
        temperature: Temperature (°C).

    Returns:
        Pressure (kPa).
    """
    return TETENS_E0 * np.exp(TETENS_A * temperature / (temperature + TETENS_B))


def vapour_flux(hourly: pd.DataFrame, params: LeafParams = DEFAULT_PARAMS) -> np.ndarray:
    """Potential vapour flux of a wet leaf at each hour (step 1 and 2 of the module).

    Args:
        hourly: Hourly frame with ``t``, ``u``, ``vt`` and optionally ``i5``.
        params: Leaf constants.

    Returns:
        Flux (mm/h), positive for evaporation, negative for dew; NaN where an input is missing.
    """
    air = hourly["t"].to_numpy(dtype=float)
    excess = np.zeros(len(air))
    if SURFACE_TEMPERATURE in hourly:
        excess = np.nan_to_num(hourly[SURFACE_TEMPERATURE].to_numpy(dtype=float) - air)
    leaf = air + np.clip(excess, -params.max_cooling, params.max_heating)
    humidity = np.clip(hourly["u"].to_numpy(dtype=float), 0.0, MAX_RH) / MAX_RH
    wind = np.maximum(hourly["vt"].to_numpy(dtype=float) / KMH_PER_MS, params.min_wind)
    gradient = params.surface_activity * saturation_pressure(leaf)
    gradient = gradient - humidity * saturation_pressure(air)
    return params.conductance * np.sqrt(wind) * gradient


def _wet_fraction(start: float, net: float, wet_film: float) -> float:
    """Part of an hour spent above the wet film when the film changes linearly.

    Args:
        start: Film at the start of the hour (mm).
        net: Net gain over the hour (mm), negative when drying.
        wet_film: Film above which the leaf is wet (mm).

    Returns:
        Fraction in [0, 1].
    """
    above = start - wet_film
    if net > 0:
        return 1.0 if above >= 0 else max(0.0, 1.0 + above / net)
    if above <= 0:
        return 0.0
    return 1.0 if above + net >= 0 else above / -net


def simulate_hourly(hourly: pd.DataFrame, params: LeafParams = DEFAULT_PARAMS) -> pd.DataFrame:
    """Simulate the water film hour by hour.

    Args:
        hourly: Hourly frame (cleaned inputs) in any row order.
        params: Leaf constants.

    Returns:
        Frame with the index of ``hourly``: ``sim_start`` and ``sim_water`` (film before and after
        the hour, mm), ``sim_flux`` (potential flux, mm/h) and ``sim_wet`` (wet fraction of the
        hour). Hours with a missing input are NaN.
    """
    order = np.lexsort((hourly[HOUR_START_COLUMN].to_numpy(), hourly[STATION_COLUMN].to_numpy()))
    data = hourly.iloc[order]
    valid = data[list(REQUIRED_INPUTS)].notna().all(axis=1).to_numpy()
    flux = np.where(valid, vapour_flux(data, params), np.nan)
    net = np.clip(data["rr"].to_numpy(dtype=float), 0.0, None) - flux

    station = data[STATION_COLUMN].to_numpy()
    step = np.diff(data[HOUR_START_COLUMN].to_numpy())
    follows = np.zeros(len(data), dtype=bool)
    follows[1:] = (station[1:] == station[:-1]) & (step == np.timedelta64(1, "h")) & valid[:-1]

    result = np.full((len(data), 3), np.nan)
    film = 0.0
    rows = zip(valid.tolist(), follows.tolist(), net.tolist(), strict=True)
    for i, (usable, continues, gain) in enumerate(rows):
        if not usable:
            continue
        start = film if continues else 0.0
        film = min(max(start + gain, 0.0), params.capacity)
        result[i] = start, film, _wet_fraction(start, gain, params.wet_film)
    out = pd.DataFrame(result, index=data.index, columns=["sim_start", "sim_water", "sim_wet"])
    out.insert(2, "sim_flux", flux)
    return out.iloc[np.argsort(order)]


def simulation_features(hourly: pd.DataFrame, params: LeafParams = DEFAULT_PARAMS) -> pd.DataFrame:
    """Daily features of the simulated leaf.

    Args:
        hourly: Hourly frame (cleaned inputs).
        params: Leaf constants.

    Returns:
        One row per station-day, sorted: ``station_id``, ``date``, wet hours of the day, of its
        morning and of its afternoon/evening, condensation potential (mm) and film at 0 h (mm).
        NaN on days with fewer than :data:`MIN_VALID_HOURS` simulated hours.
    """
    simulated = simulate_hourly(hourly, params)
    wet = simulated["sim_wet"]
    morning = hourly[HOUR_COLUMN] <= NOON_HOUR
    table = pd.DataFrame(
        {
            STATION_COLUMN: hourly[STATION_COLUMN],
            DATE_COLUMN: hourly[DATE_COLUMN],
            "sim_wet_hours": wet,
            "sim_wet_hours_am": wet.where(morning),
            "sim_wet_hours_pm": wet.where(~morning),
            "sim_dew_mm": (-simulated["sim_flux"]).clip(lower=0.0),
            "sim_start_water": simulated["sim_start"].where(hourly[HOUR_COLUMN] == 1),
        }
    )
    grouped = table.groupby([STATION_COLUMN, DATE_COLUMN])
    daily = grouped[list(SIMULATION_FEATURES)].sum(min_count=1)
    enough = grouped["sim_wet_hours"].count() >= MIN_VALID_HOURS
    return daily.where(enough, axis=0).reset_index()
