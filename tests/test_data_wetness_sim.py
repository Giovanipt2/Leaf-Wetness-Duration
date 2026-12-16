"""Tests of the physical leaf-water simulation (DEC-063): energy balance, bucket, features."""

import numpy as np
import pandas as pd
import pytest

from leafwet.data.bundle import DataBundle
from leafwet.data.wetness_sim import (
    SimParams,
    run_bucket,
    simulate_hourly,
    simulation_daily_features,
    water_flux,
)

PARAMS = SimParams()
"""Default parameters."""

SEA_LEVEL = np.array([101.3])
"""Pressure at sea level (kPa)."""


def flux_of(t: float, u: float, rg: float, wind: float, cloud: float) -> float:
    """Water flux of one hour (mm, positive = evaporation)."""
    return float(
        water_flux(
            np.array([t]), np.array([u]), np.array([rg]), np.array([wind]), np.array([cloud]),
            SEA_LEVEL, PARAMS,
        )[0]
    )  # fmt: skip


def test_clear_calm_saturated_night_condenses_dew() -> None:
    """A clear, calm night at 100 % humidity deposits dew at a realistic rate (< 0.1 mm/h)."""
    dew = flux_of(t=8.0, u=100.0, rg=0.0, wind=0.5, cloud=0.0)
    assert -0.1 < dew < -0.01


def test_overcast_night_and_sunny_dry_day() -> None:
    """Clouds stop the radiative loss; sun and dry air evaporate fast."""
    overcast = flux_of(t=8.0, u=100.0, rg=0.0, wind=0.5, cloud=1.0)
    sunny = flux_of(t=25.0, u=40.0, rg=250.0, wind=3.0, cloud=0.0)
    assert overcast == pytest.approx(0.0, abs=1e-3)
    assert sunny > 0.3


def test_bucket_fills_with_rain_and_dries() -> None:
    """Rain fills up to the capacity; evaporation empties; wetness follows the threshold."""
    rain = np.array([[1.0, 0.0, 0.0, 0.0]])
    flux = np.array([[0.0, 0.2, 0.2, 0.2]])
    start, water, wet = run_bucket(rain, flux, PARAMS)
    np.testing.assert_allclose(water[0], [0.3, 0.1, 0.0, 0.0])
    np.testing.assert_allclose(start[0], [0.0, 0.3, 0.1, 0.0])
    # Hour 3 dries from 0.1 to 0 mm: wet while above 0.02 mm, i.e. 80 % of the hour.
    np.testing.assert_allclose(wet[0], [1.0 - 0.02 / 0.3, 1.0, 0.8, 0.0])


def make_bundle(hours: int = 48) -> DataBundle:
    """One station, two days: rain in the first hour, then dry sunny weather."""
    start = pd.Timestamp("2019-07-01")
    hour_start = pd.date_range(start, periods=hours, freq="h")
    heure = (hour_start.hour + 1).to_numpy()
    hourly = pd.DataFrame(
        {
            "station_id": "s1",
            "date": hour_start.floor("D"),
            "heure": heure,
            "hour_start": hour_start,
            "t": 20.0,
            "u": 60.0,
            "rr": np.r_[2.0, np.zeros(hours - 1)],
            "rg": np.where((heure > 6) & (heure < 21), 200.0, 0.0),
            "vt": 7.2,
        }
    )
    daily = pd.DataFrame({"station_id": "s1", "date": pd.date_range(start, periods=2, freq="D")})
    stations = pd.DataFrame(
        {"station_id": ["s1"], "latitude": [45.0], "longitude": [2.0], "altitude": [100]}
    )
    return DataBundle(daily, hourly, stations)


def test_simulate_hourly_is_aligned_and_marks_missing_inputs() -> None:
    """One output row per hourly row; an hour without temperature has NaN wetness."""
    bundle = make_bundle()
    bundle.hourly.loc[5, "t"] = np.nan
    simulated = simulate_hourly(bundle)
    assert simulated.index.equals(bundle.hourly.index)
    assert np.isnan(simulated.loc[5, "sim_wet"])
    assert simulated.loc[0, "sim_wet"] > 0.9


def test_daily_features_need_enough_valid_hours() -> None:
    """A day with fewer than 20 valid hours has NaN features; a full day is computed."""
    bundle = make_bundle()
    bundle.hourly.loc[24:30, "t"] = np.nan
    features = simulation_daily_features(bundle)
    assert len(features) == 2
    assert features.loc[0, "sim_dh"] > 0
    assert np.isnan(features.loc[1, "sim_dh"])
