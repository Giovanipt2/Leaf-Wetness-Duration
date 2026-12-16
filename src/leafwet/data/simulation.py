"""Simplified mechanistic leaf wetness model (SMLW) of Dhakar et al. (2025), family D.

Reference: R. Dhakar, B. R. Amogi, G. S. Kothawade, L. R. Khot, "Simplified mechanistic model for
estimating leaf wetness", Agricultural and Forest Meteorology 363 (2025) 110399,
https://doi.org/10.1016/j.agrformet.2025.110399. Equation numbers below are those of the article.

Every 15 minutes (``docs/sim.md`` gives the details)::

    LW = Df + Ri − E,   T_air > 0 °C                                     (2)

* **dewfall** ``Df``: heat exchanged by the leaf (longwave + convection + evapotranspiration)
  times the dew-point depression DPD (3–6); zero when DPD exceeds ``critical_dpd`` (11, variant
  M2 = SMLW_DPD, the variant recommended by the article; ``critical_dpd=None`` is variant M1);
* **rain interception** ``Ri``: measured rain, ``LW`` being limited to 0.6 mm;
* **evaporation** ``E``: aerodynamic term of the SWEB model times the wet fraction (7–10).

The leaf is wet while ``LW > 0``. Eq. 2 has no term for the water of the previous step, so a step
does not depend on the one before (``accumulate=True`` adds that memory, as an extension). The
article's inputs are air temperature, dew point, relative humidity, wind and rain. Our hourly
values are held constant over the four quarters of an hour.

Nothing is learned and the target is never read, so the same call serves ``fit`` and ``predict``.
The points where the printed article is incomplete or inconsistent in its units, and the reading
chosen here, are listed in ``docs/sim.md``; each is a field of :class:`LeafParams`.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from leafwet.data.constants import DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN, STATION_COLUMN
from leafwet.data.engineered import (
    KMH_PER_MS,
    MAX_RH,
    TETENS_A,
    TETENS_B,
    TETENS_E0,
    dew_point,
)

REQUIRED_INPUTS = ("t", "u", "rr", "vt")
"""Hourly inputs an hour needs to be simulated (the dew point is derived from ``t`` and ``u``)."""

MIN_VALID_HOURS = 20
"""Simulated hours a day needs for its features (D-coverage)."""

NOON_HOUR = 12
"""Last ``heure`` of the morning half of the day."""

STEPS_PER_HOUR = 4
"""15-minute steps in an hour (article §2.3.3)."""

STEP_SECONDS = 60 * 15
"""Seconds of a step (Eq. 6)."""

STEFAN_BOLTZMANN = 5.67e-8
"""σ (W m⁻² K⁻⁴), Eq. 3."""

AIR_DENSITY = 1.293
"""ρa (kg m⁻³), Eq. 3."""

AIR_HEAT_CAPACITY = 1005.0
"""Cp (J kg⁻¹ K⁻¹), Eq. 3."""

AIR_VISCOSITY = 15.1e-6
"""υ, kinematic viscosity of air (m² s⁻¹), Eq. 4."""

AIR_THERMAL_DIFFUSIVITY = 2.15e-5
"""κ (m² s⁻¹), Eq. 4."""

VAPOUR_DIFFUSIVITY = 2.12e-5
"""Dwv, diffusion coefficient of water vapour (m² s⁻¹), Eq. 5."""

KELVIN = 273.15
"""0 °C in kelvin."""

CM_PER_MIN = 6000.0
"""1 m/s in cm/min, the unit of ``Uc`` and of the transfer coefficient (Table 3)."""

DPD_TOLERANCE = 1e-9
"""Dew-point depressions below this (°C) are rounding noise of saturated air."""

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
    """Parameters of the SMLW model; defaults = "Bayesian optimized values" of Table 2.

    Attributes:
        reference_height: Zref (m).
        canopy_height: Zc (m).
        alpha: Shape factor of the wind profile.
        drop_constant: Cd, shape constant of drops (cm^0.5 min^-0.5).
        film_constant: Cf, shape constant of a film (cm^0.5 min^-0.5).
        critical_dpd: DPDc (°C) above which no dew forms (variant M2); None for variant M1.
        max_wet_fraction: Wmax.
        wettable_fraction: Wf.
        leaf_dimension: d (m).
        stomata_density: n (m⁻²).
        pore_diameter: Dp (m).
        pore_length: Lp (m).
        capacity: Upper limit of LW (mm), §2.3.1.3.
        psychrometric: γ (kPa K⁻¹): the printed number, read in the unit of Δ (Table 3).
        emissivity: ε; **not given in the article**.
        latent_heat: λ (J kg⁻¹); **not given in the article**.
        displacement_ratio: Zd / Zc; **not given in the article**.
        roughness_ratio: Z0 / Zc; **not given in the article**.
        accumulate: False (default) applies Eq. 2 as printed, to each step alone; True carries
            LW over from one step to the next (a water budget, not written in the article).
        printed_wind_profile: Whether Eq. 9 uses ``(1 − Zc) / Zref`` as printed instead of the
            dimensionless ``1 − Zc / Zref`` of the profile it cites.
    """

    reference_height: float = 0.2
    canopy_height: float = 0.15
    alpha: float = 1.41
    drop_constant: float = 4.23
    film_constant: float = 1.78
    critical_dpd: float | None = 1.85
    max_wet_fraction: float = 0.718
    wettable_fraction: float = 0.368
    leaf_dimension: float = 0.12
    stomata_density: float = 25e7
    pore_diameter: float = 6.23e-6
    pore_length: float = 2.5e-6
    capacity: float = 0.6
    psychrometric: float = 0.24567
    emissivity: float = 0.97
    latent_heat: float = 2.45e6
    displacement_ratio: float = 2 / 3
    roughness_ratio: float = 0.123
    accumulate: bool = False
    printed_wind_profile: bool = False

    def __post_init__(self) -> None:
        """Reject parameters without physical meaning.

        Raises:
            ValueError: If a parameter is out of range.
        """
        positive = (
            "reference_height", "canopy_height", "leaf_dimension", "stomata_density",
            "pore_diameter", "pore_length", "capacity", "psychrometric", "latent_heat",
            "roughness_ratio",
        )  # fmt: skip
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("max_wet_fraction", "wettable_fraction", "emissivity"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.critical_dpd is not None and self.critical_dpd < 0:
            raise ValueError("critical_dpd must be >= 0 or None")
        if self.canopy_height > self.reference_height:
            raise ValueError("canopy_height must not exceed reference_height")
        if not 0 <= self.displacement_ratio < 1 - self.roughness_ratio:
            raise ValueError("displacement_ratio must be in [0, 1 - roughness_ratio)")


DEFAULT_PARAMS = LeafParams()
"""Optimised leaf of the article (variant M2)."""


def saturation_pressure(temperature: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure SVP (Tetens; the article does not name its formula).

    Args:
        temperature: Temperature (°C).

    Returns:
        Pressure (kPa).
    """
    return TETENS_E0 * np.exp(TETENS_A * temperature / (temperature + TETENS_B))


def saturation_slope(temperature: np.ndarray) -> np.ndarray:
    """Slope Δ of the saturation vapour pressure (derivative of the Tetens formula).

    Args:
        temperature: Temperature (°C).

    Returns:
        Slope (kPa °C⁻¹).
    """
    return TETENS_A * TETENS_B * saturation_pressure(temperature) / (temperature + TETENS_B) ** 2


def stomatal_resistance(params: LeafParams = DEFAULT_PARAMS) -> float:
    """Stomatal resistance rS (Eq. 5).

    Args:
        params: Model parameters.

    Returns:
        Resistance (s/m).
    """
    path = params.pore_length + math.pi * params.pore_diameter / 8
    area = math.pi * params.stomata_density * params.pore_diameter**2
    return 4 * path / (area * VAPOUR_DIFFUSIVITY)


def canopy_wind_ratio(params: LeafParams = DEFAULT_PARAMS) -> float:
    """Wind at canopy height over measured wind, Uc / Uz (Eq. 9).

    Args:
        params: Model parameters.

    Returns:
        Dimensionless ratio.
    """
    displacement = params.displacement_ratio * params.canopy_height
    roughness = params.roughness_ratio * params.canopy_height
    logarithmic = math.log((params.canopy_height - displacement) / roughness) / math.log(
        (params.reference_height - displacement) / roughness
    )
    if params.printed_wind_profile:
        depth = (1 - params.canopy_height) / params.reference_height
    else:
        depth = 1 - params.canopy_height / params.reference_height
    return logarithmic * (1 + params.alpha * depth) ** -2


def dewfall(hourly: pd.DataFrame, params: LeafParams = DEFAULT_PARAMS) -> np.ndarray:
    """Dewfall Df of one 15-minute step (Eqs. 3–6 and 11).

    Args:
        hourly: Hourly frame with ``t``, ``u`` and ``vt``.
        params: Model parameters.

    Returns:
        Dewfall (mm per step); NaN where an input is missing.
    """
    air = hourly["t"].to_numpy(dtype=float)
    depression = air - dew_point(air, hourly["u"].to_numpy(dtype=float))
    depression = np.where(depression < DPD_TOLERANCE, 0.0, depression) + 0.0 * depression
    wind = np.clip(hourly["vt"].to_numpy(dtype=float) / KMH_PER_MS, 0.0, None)
    reynolds = wind * params.leaf_dimension / AIR_VISCOSITY
    # 1 / rB (Eq. 4): finite without wind, unlike rB.
    boundary = 0.72 * reynolds**0.6 * AIR_THERMAL_DIFFUSIVITY / params.leaf_dimension
    vapour = boundary / (1 + boundary * stomatal_resistance(params))  # 1 / (rB + rS)
    heat = AIR_DENSITY * AIR_HEAT_CAPACITY
    coefficient = (
        4 * params.emissivity * STEFAN_BOLTZMANN * (air + KELVIN) ** 3
        + heat * boundary
        + heat * saturation_slope(air) / params.psychrometric * vapour
    )
    # Eqs. 3 and 6 give J m⁻² per step; λ converts them to kg m⁻² = mm.
    dew = coefficient * depression * STEP_SECONDS / params.latent_heat
    if params.critical_dpd is not None:
        dew = np.where(depression > params.critical_dpd, 0.0, dew)
    return dew


def evaporation(hourly: pd.DataFrame, params: LeafParams = DEFAULT_PARAMS) -> np.ndarray:
    """Evaporation E of one 15-minute step (Eqs. 7–10).

    Args:
        hourly: Hourly frame with ``t``, ``u`` and ``vt``.
        params: Model parameters.

    Returns:
        Evaporation (mm per step); NaN where an input is missing.
    """
    air = hourly["t"].to_numpy(dtype=float)
    humidity = np.clip(hourly["u"].to_numpy(dtype=float), 0.0, MAX_RH) / MAX_RH
    deficit = saturation_pressure(air) * (1 - humidity)
    wind = np.clip(hourly["vt"].to_numpy(dtype=float) / KMH_PER_MS, 0.0, None)
    canopy_wind = wind * canopy_wind_ratio(params) * CM_PER_MIN
    wettability = (
        params.max_wet_fraction * params.film_constant
        + (1 - params.max_wet_fraction) * params.drop_constant
    )
    transfer = wettability * np.sqrt(canopy_wind) / CM_PER_MIN  # h, back in m/s
    slope = saturation_slope(air)
    heat = AIR_DENSITY * AIR_HEAT_CAPACITY * transfer / slope * deficit
    potential = slope / ((params.psychrometric + slope) * params.latent_heat) * heat
    return potential * STEP_SECONDS * params.wettable_fraction * params.max_wet_fraction


def _hour_budget(start: float, net: float, capacity: float) -> tuple[float, float]:
    """Water budget of the four equal steps of an hour.

    The net gain is the same at each step, so the film moves in one direction only and the four
    clipped steps have a closed form.

    Args:
        start: LW at the start of the hour (mm).
        net: Net gain of each step (mm).
        capacity: Upper limit of LW (mm).

    Returns:
        ``(end, wet)``: LW after the hour (mm) and share of the steps with LW > 0.
    """
    end = min(max(start + STEPS_PER_HOUR * net, 0.0), capacity)
    if net >= 0:
        return end, 1.0 if end > 0 else 0.0
    steps = math.ceil(start / -net) - 1
    return end, min(max(steps, 0), STEPS_PER_HOUR) / STEPS_PER_HOUR


def simulate_hourly(hourly: pd.DataFrame, params: LeafParams = DEFAULT_PARAMS) -> pd.DataFrame:
    """Simulate leaf wetness hour by hour (four 15-minute steps per hour).

    The film restarts dry after a gap or an hour with a missing input (DEC-012). At
    ``T_air`` ≤ 0 °C the model does not apply (Eq. 2, no frost or snow): LW is 0.

    Args:
        hourly: Hourly frame (cleaned inputs) in any row order.
        params: Model parameters.

    Returns:
        Frame with the index of ``hourly``: ``sim_start`` and ``sim_water`` (LW before and after
        the hour, mm), ``sim_flux`` (E − Df, mm/h), ``sim_wet`` (share of the hour's steps with
        LW > 0) and ``sim_dew`` (Df, mm/h). Hours with a missing input are NaN.
    """
    order = np.lexsort((hourly[HOUR_START_COLUMN].to_numpy(), hourly[STATION_COLUMN].to_numpy()))
    data = hourly.iloc[order]
    valid = data[list(REQUIRED_INPUTS)].notna().all(axis=1).to_numpy()
    liquid = data["t"].to_numpy(dtype=float) > 0
    dew = np.where(valid, np.where(liquid, dewfall(data, params), 0.0), np.nan)
    loss = np.where(valid, np.where(liquid, evaporation(data, params), 0.0), np.nan)
    rain = np.clip(data["rr"].to_numpy(dtype=float), 0.0, None) / STEPS_PER_HOUR
    net = rain + dew - loss

    station = data[STATION_COLUMN].to_numpy()
    step = np.diff(data[HOUR_START_COLUMN].to_numpy())
    follows = np.zeros(len(data), dtype=bool)
    follows[1:] = (station[1:] == station[:-1]) & (step == np.timedelta64(1, "h")) & valid[:-1]

    result = np.full((len(data), 3), np.nan)
    film = 0.0
    rows = zip(valid.tolist(), liquid.tolist(), follows.tolist(), net.tolist(), strict=True)
    for i, (usable, above_zero, continues, gain) in enumerate(rows):
        if not usable:
            continue
        start = film if continues else 0.0
        if not above_zero:
            film, wet = 0.0, 0.0
        elif params.accumulate:
            film, wet = _hour_budget(start, gain, params.capacity)
        else:
            film, wet = min(max(gain, 0.0), params.capacity), float(gain > 0)
        result[i] = start, film, wet
    out = pd.DataFrame(result, index=data.index, columns=["sim_start", "sim_water", "sim_wet"])
    out.insert(2, "sim_flux", (loss - dew) * STEPS_PER_HOUR)
    out["sim_dew"] = dew * STEPS_PER_HOUR
    return out.iloc[np.argsort(order)]


def simulation_features(hourly: pd.DataFrame, params: LeafParams = DEFAULT_PARAMS) -> pd.DataFrame:
    """Daily features of the simulated leaf.

    Args:
        hourly: Hourly frame (cleaned inputs).
        params: Model parameters.

    Returns:
        One row per station-day, sorted: ``station_id``, ``date``, wet hours of the day, of its
        morning and of its afternoon/evening, dewfall (mm) and LW at 0 h (mm). NaN on days with
        fewer than :data:`MIN_VALID_HOURS` simulated hours.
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
            "sim_dew_mm": simulated["sim_dew"],
            "sim_start_water": simulated["sim_start"].where(hourly[HOUR_COLUMN] == 1),
        }
    )
    grouped = table.groupby([STATION_COLUMN, DATE_COLUMN])
    daily = grouped[list(SIMULATION_FEATURES)].sum(min_count=1)
    enough = grouped["sim_wet_hours"].count() >= MIN_VALID_HOURS
    return daily.where(enough, axis=0).reset_index()
