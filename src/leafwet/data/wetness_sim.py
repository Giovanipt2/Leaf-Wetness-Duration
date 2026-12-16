"""Physical leaf-water simulation: an hourly bucket driven by an energy balance (DEC-063).

A wet leaf (or the flat sensor plate) holds a film of water ``W`` (mm) between 0 and a capacity.
Each hour of a station's record:

* **rain** fills the bucket (``rr``, up to the capacity);
* **condensation / evaporation** follow the Penman–Monteith equation for a wet surface (no
  stomatal resistance): ``λE = (Δ·Rn + ρ·cp·VPD·g_a) / (Δ + γ)``, negative at night when the
  surface loses more long-wave radiation than it gets (dew), positive when it dries;

  * ``Rn = (1 − albedo)·Rs + (ε_sky − 1)·σ·T⁴`` (isothermal net radiation): ``Rs`` from the
    measured ``rg``; the sky emissivity from Brutsaert's clear-sky formula raised toward 1 by the
    cloud fraction (ERA5 total cloud cover when attached, a constant otherwise) — the night
    radiative cooling the stations do not measure;
  * ``g_a``: leaf boundary-layer conductance ``0.135·√(u/d)`` mol m⁻² s⁻¹ (Campbell & Norman,
    1998) with the station wind reduced to leaf height;

* the surface is **wet** while ``W`` exceeds a small threshold; within an hour the wet fraction
  is interpolated linearly between the start and end states.

The parameters are fixed physical values (:class:`SimParams`), nothing is fitted, so the same call
serves ``fit`` and ``predict``. The state is carried through short input gaps (the flux of an
hour with a missing input counts as 0 and its wetness is NaN). Stations are simulated together on
a common hourly axis, so the sequential loop runs once per hour, vectorised over stations.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN, STATION_COLUMN
from leafwet.data.engineered import KMH_PER_MS, NIGHT_END_HOUR, NIGHT_MAX_RG, NIGHT_START_HOUR

STEFAN_BOLTZMANN = 5.67e-8
"""Stefan–Boltzmann constant (W m⁻² K⁻⁴)."""

KELVIN = 273.15
"""0 °C in kelvin."""

LATENT_HEAT = 2.45e6
"""Latent heat of vaporisation (J kg⁻¹)."""

VOLUMETRIC_HEAT = 1216.0
"""ρ·cp of air (J m⁻³ K⁻¹)."""

MOLAR_DENSITY = 41.6
"""Molar density of air (mol m⁻³), converts mol m⁻² s⁻¹ to m s⁻¹."""

SEA_LEVEL_PRESSURE = 101.3
"""Standard sea-level pressure (kPa)."""

PSYCHROMETRIC_FACTOR = 0.000665
"""γ / P (K⁻¹), FAO-56 equation 8."""

J_CM2_PER_HOUR_TO_W_M2 = 1e4 / 3600
"""Converts an hourly ``rg`` in J cm⁻² to a mean flux in W m⁻²."""

SECONDS_PER_HOUR = 3600.0
"""Seconds in an hour."""

PERCENT = 100.0
"""Percent scale of humidity and cloud cover."""

FIRST_HOUR = 1
"""``heure`` of the first hour of a civil day."""

MIN_VALID_HOURS = 20
"""Valid simulated hours a day needs for its daily wetness features (D-coverage)."""


@dataclass(frozen=True)
class SimParams:
    """Fixed physical parameters of the simulation.

    Attributes:
        capacity_mm: Water the surface can hold (mm).
        wet_threshold_mm: Film above which the surface counts as wet (mm).
        albedo: Short-wave albedo of the surface.
        leaf_size_m: Characteristic dimension of the leaf / plate (m).
        wind_height_factor: Ratio of the wind at leaf height to the station wind.
        min_wind_ms: Floor of the leaf-height wind (free convection, m s⁻¹).
        fallback_cloud: Cloud fraction used when no ERA5 cloud cover is available.
    """

    capacity_mm: float = 0.3
    wet_threshold_mm: float = 0.02
    albedo: float = 0.23
    leaf_size_m: float = 0.05
    wind_height_factor: float = 0.6
    min_wind_ms: float = 0.1
    fallback_cloud: float = 0.5


def saturation_vapour_pressure(temperature: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure (kPa), FAO-56 equation 11.

    Args:
        temperature: Air temperature (°C).

    Returns:
        ``e_s`` in kPa.
    """
    return 0.6108 * np.exp(17.27 * temperature / (temperature + 237.3))


def station_pressure(altitude: np.ndarray) -> np.ndarray:
    """Mean atmospheric pressure at an altitude (kPa), FAO-56 equation 7.

    Args:
        altitude: Altitude (m).

    Returns:
        Pressure in kPa.
    """
    return SEA_LEVEL_PRESSURE * ((293.0 - 0.0065 * altitude) / 293.0) ** 5.26


def water_flux(
    temperature: np.ndarray,
    humidity: np.ndarray,
    rg: np.ndarray,
    wind_ms: np.ndarray,
    cloud: np.ndarray,
    pressure: np.ndarray,
    params: SimParams,
) -> np.ndarray:
    """Evaporation (positive) or condensation (negative) of a wet surface over one hour.

    Args:
        temperature: Air temperature (°C).
        humidity: Relative humidity (%).
        rg: Global radiation over the hour (J cm⁻²).
        wind_ms: Station wind (m s⁻¹).
        cloud: Cloud fraction (0–1).
        pressure: Atmospheric pressure (kPa).
        params: Simulation parameters.

    Returns:
        Water flux in mm per hour (NaN where an input is missing).
    """
    kelvin = temperature + KELVIN
    e_sat = saturation_vapour_pressure(temperature)
    e_air = e_sat * np.clip(humidity, 0.0, PERCENT) / PERCENT
    slope = 4098.0 * e_sat / (temperature + 237.3) ** 2
    gamma = PSYCHROMETRIC_FACTOR * pressure
    clear_sky = 1.24 * (np.clip(e_air, 1e-6, None) * 10.0 / kelvin) ** (1.0 / 7.0)
    sky = clear_sky * (1.0 - cloud) + cloud
    long_wave = (sky - 1.0) * STEFAN_BOLTZMANN * kelvin**4
    net = (1.0 - params.albedo) * np.clip(rg, 0.0, None) * J_CM2_PER_HOUR_TO_W_M2 + long_wave
    leaf_wind = np.maximum(wind_ms * params.wind_height_factor, params.min_wind_ms)
    conductance = 0.135 * np.sqrt(leaf_wind / params.leaf_size_m) / MOLAR_DENSITY
    latent = (slope * net + VOLUMETRIC_HEAT * (e_sat - e_air) * conductance) / (slope + gamma)
    return latent / LATENT_HEAT * SECONDS_PER_HOUR


def run_bucket(
    rain: np.ndarray, flux: np.ndarray, params: SimParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the water film hour by hour.

    Args:
        rain: Rain of each hour, ``[n_stations, n_hours]`` (mm; NaN counts as 0).
        flux: Water flux of each hour (mm; NaN counts as 0).
        params: Simulation parameters.

    Returns:
        ``(start, water, wet)``: the film at the start and at the end of each hour (mm) and the
        wet fraction of each hour (0–1), all ``[n_stations, n_hours]``.
    """
    gain = np.nan_to_num(np.clip(rain, 0.0, None)) - np.nan_to_num(flux)
    water = np.empty_like(gain)
    state = np.zeros(gain.shape[0])
    for hour in range(gain.shape[1]):
        state = np.clip(state + gain[:, hour], 0.0, params.capacity_mm)
        water[:, hour] = state
    start = np.concatenate([np.zeros((gain.shape[0], 1)), water[:, :-1]], axis=1)
    threshold = params.wet_threshold_mm
    above_start, above_end = start > threshold, water > threshold
    change = water - start
    crossing = np.divide(
        np.where(above_end, water - threshold, threshold - water),
        np.abs(change),
        out=np.zeros_like(change),
        where=np.abs(change) > 0,
    )
    wet = np.where(
        above_start & above_end,
        1.0,
        np.where(
            above_start | above_end,
            np.where(above_end, crossing, 1.0 - crossing),
            0.0,
        ),
    )
    return start, water, np.clip(wet, 0.0, 1.0)


def simulate_hourly(bundle: DataBundle, params: SimParams | None = None) -> pd.DataFrame:
    """Simulated water film and wetness of every hourly row of a bundle.

    Args:
        bundle: Bundle (cleaned inputs; ERA5 ``e5_cc`` is used when the hourly frame has it).
        params: Simulation parameters (defaults when None).

    Returns:
        Frame aligned with ``bundle.hourly`` (same index): ``sim_w_start`` and ``sim_w`` (film
        at the start and end of the hour, mm), ``sim_wet`` (0–1, NaN where an input is missing)
        and ``sim_flux`` (mm h⁻¹, negative = condensation).
    """
    params = params or SimParams()
    hourly = bundle.hourly

    def column(name: str) -> np.ndarray:
        if name not in hourly:
            return np.full(len(hourly), np.nan)
        return hourly[name].to_numpy(dtype=float)

    altitude = (
        hourly[STATION_COLUMN]
        .map(bundle.stations.set_index(STATION_COLUMN)["altitude"])
        .to_numpy(dtype=float)
    )
    cloud = column("e5_cc") / PERCENT
    cloud = np.where(np.isnan(cloud), params.fallback_cloud, np.clip(cloud, 0.0, 1.0))
    flux = water_flux(
        column("t"),
        column("u"),
        column("rg"),
        column("vt") / KMH_PER_MS,
        cloud,
        station_pressure(np.nan_to_num(altitude)),
        params,
    )
    stations, station_index = np.unique(hourly[STATION_COLUMN].to_numpy(), return_inverse=True)
    times = hourly[HOUR_START_COLUMN]
    origin = times.min()
    time_index = ((times - origin) / pd.Timedelta(hours=1)).to_numpy().astype(np.int64)
    shape = (len(stations), int(time_index.max()) + 1 if len(time_index) else 0)
    rain_grid, flux_grid = np.full(shape, np.nan), np.full(shape, np.nan)
    rain_grid[station_index, time_index] = column("rr")
    flux_grid[station_index, time_index] = flux
    start, water, wet = run_bucket(rain_grid, flux_grid, params)
    wet_rows = wet[station_index, time_index]
    return pd.DataFrame(
        {
            "sim_w_start": start[station_index, time_index],
            "sim_w": water[station_index, time_index],
            "sim_wet": np.where(np.isnan(flux), np.nan, wet_rows),
            "sim_flux": flux,
        },
        index=hourly.index,
    )


def simulation_daily_features(bundle: DataBundle, params: SimParams | None = None) -> pd.DataFrame:
    """Daily features of the simulation, aligned with ``bundle.daily``.

    Args:
        bundle: Bundle (cleaned inputs, optionally with ERA5 columns).
        params: Simulation parameters (defaults when None).

    Returns:
        ``sim_dh`` (simulated wet hours of the civil day), its night and day parts, condensed and
        evaporated water (mm), the film at the start of the day and its daily maximum (mm); NaN
        when the day has fewer than :data:`MIN_VALID_HOURS` valid hours.
    """
    hourly = bundle.hourly
    simulated = simulate_hourly(bundle, params)
    rg = hourly["rg"].to_numpy(dtype=float) if "rg" in hourly else np.full(len(hourly), np.nan)
    clock = hourly[HOUR_COLUMN].to_numpy()
    clock_night = (clock >= NIGHT_START_HOUR) | (clock <= NIGHT_END_HOUR)
    night = np.where(np.isnan(rg), clock_night, rg <= NIGHT_MAX_RG)
    wet = simulated["sim_wet"].to_numpy()
    flux = simulated["sim_flux"].to_numpy()
    water = simulated["sim_w"].to_numpy()
    first_hour = clock == FIRST_HOUR
    frame = pd.DataFrame(
        {
            STATION_COLUMN: hourly[STATION_COLUMN].to_numpy(),
            DATE_COLUMN: hourly[DATE_COLUMN].to_numpy(),
            "valid": ~np.isnan(wet),
            "sim_dh": wet,
            "sim_dh_night": np.where(night, wet, 0.0),
            "sim_dh_day": np.where(night, 0.0, wet),
            "sim_dew_mm": np.clip(-np.nan_to_num(flux), 0.0, None),
            "sim_evap_mm": np.clip(np.nan_to_num(flux), 0.0, None),
            "sim_w_max": water,
            "sim_w_start": np.where(first_hour, simulated["sim_w_start"].to_numpy(), np.nan),
        }
    )
    grouped = frame.groupby([STATION_COLUMN, DATE_COLUMN], sort=False)
    sums = ["sim_dh", "sim_dh_night", "sim_dh_day", "sim_dew_mm", "sim_evap_mm"]
    table = pd.concat(
        [
            grouped["valid"].sum().rename("n_valid"),
            grouped[sums].sum(),
            grouped["sim_w_max"].max(),
            grouped["sim_w_start"].max(),
        ],
        axis=1,
    )
    table.loc[table["n_valid"] < MIN_VALID_HOURS, [*sums, "sim_w_max", "sim_w_start"]] = np.nan
    table = table.drop(columns="n_valid").reset_index()
    keys = bundle.daily[[STATION_COLUMN, DATE_COLUMN]].reset_index(drop=True)
    merged = keys.merge(table, on=[STATION_COLUMN, DATE_COLUMN], how="left", validate="1:1")
    return merged.drop(columns=[STATION_COLUMN, DATE_COLUMN])
