"""Tests of the SMLW leaf wetness model (Dhakar et al. 2025): equations, then mechanisms."""

import math

import numpy as np
import pandas as pd
import pytest

from leafwet.data.engineered import dew_point
from leafwet.data.simulation import (
    SIMULATION_FEATURES,
    LeafParams,
    canopy_wind_ratio,
    dewfall,
    evaporation,
    saturation_pressure,
    saturation_slope,
    simulate_hourly,
    simulation_features,
    stomatal_resistance,
)

BUDGET = LeafParams(accumulate=True)
"""Extension with water carried over between steps."""


def weather(hours: int = 24, **columns: object) -> pd.DataFrame:
    """Hourly weather of one station: mild, dry air and no rain unless overridden.

    Args:
        hours: Number of consecutive hours from 2020-01-01 0 h.
        **columns: Values (scalar or one per hour) replacing the defaults.

    Returns:
        Hourly frame.
    """
    start = pd.date_range("2020-01-01", periods=hours, freq="h")
    frame = pd.DataFrame(
        {"station_id": "s1", "date": start.normalize(), "heure": start.hour + 1,
         "hour_start": start, "t": 15.0, "u": 60.0, "rr": 0.0, "vt": 3.6}
    )  # fmt: skip
    return frame.assign(**columns)


def test_defaults_are_the_optimised_values_of_table_2() -> None:
    """The parameters given by the article are not altered."""
    params = LeafParams()
    table_2 = {
        "reference_height": 0.2, "canopy_height": 0.15, "alpha": 1.41, "drop_constant": 4.23,
        "film_constant": 1.78, "critical_dpd": 1.85, "max_wet_fraction": 0.718,
        "wettable_fraction": 0.368, "leaf_dimension": 0.12, "stomata_density": 25e7,
        "pore_diameter": 6.23e-6, "pore_length": 2.5e-6, "capacity": 0.6,
    }  # fmt: skip
    assert {name: getattr(params, name) for name in table_2} == table_2
    assert not params.accumulate


def test_dewfall_matches_equations_3_to_6() -> None:
    """Dewfall equals the equations written out by hand for 1 m/s and 90 % humidity."""
    frame = weather(1, u=90.0)
    r_b = 0.12 / (0.72 * (1.0 * 0.12 / 15.1e-6) ** 0.6 * 2.15e-5)
    pore = 2.5e-6 + math.pi * 6.23e-6 / 8
    r_s = 4 * pore / (math.pi * 25e7 * 6.23e-6**2 * 2.12e-5)
    assert stomatal_resistance() == pytest.approx(r_s)
    slope = saturation_slope(np.array([15.0]))[0]
    heat = 1.293 * 1005
    watts = 4 * 0.97 * 5.67e-8 * 288.15**3 + heat / r_b + heat * slope / (0.24567 * (r_b + r_s))
    depression = 15.0 - dew_point(np.array([15.0]), np.array([90.0]))[0]
    assert dewfall(frame)[0] == pytest.approx(watts * depression * 900 / 2.45e6)


def test_evaporation_matches_equations_7_to_10() -> None:
    """Evaporation equals the equations written out by hand for 1 m/s and 60 % humidity."""
    ratio = math.log(0.05 / 0.01845) / math.log(0.1 / 0.01845) * (1 + 1.41 * 0.25) ** -2
    assert canopy_wind_ratio() == pytest.approx(ratio)
    c = 0.718 * 1.78 + (1 - 0.718) * 4.23
    transfer = c * math.sqrt(6000 * ratio) / 6000
    air = np.array([15.0])
    deficit = 0.4 * saturation_pressure(air)[0]
    potential = 1.293 * 1005 * transfer * deficit / ((0.24567 + saturation_slope(air)[0]) * 2.45e6)
    assert evaporation(weather(1))[0] == pytest.approx(potential * 900 * 0.368 * 0.718)


def test_slope_is_the_derivative_of_saturation_pressure() -> None:
    """Δ agrees with a finite difference."""
    air = np.array([0.0, 15.0, 35.0])
    numeric = (saturation_pressure(air + 1e-4) - saturation_pressure(air - 1e-4)) / 2e-4
    np.testing.assert_allclose(saturation_slope(air), numeric, rtol=1e-6)


def test_critical_depression_separates_the_two_variants() -> None:
    """Dry air gives no dew in M2 (Eq. 11) but does in M1."""
    assert dewfall(weather(1))[0] == 0
    assert dewfall(weather(1), LeafParams(critical_dpd=None))[0] > 0


def test_dry_weather_stays_dry_and_humid_air_is_wet() -> None:
    """Without rain the leaf is wet only below the critical dew-point depression."""
    assert simulation_features(weather())["sim_wet_hours"].tolist() == [0.0]
    assert simulation_features(weather(u=92.0))["sim_wet_hours"].tolist() == [24.0]


def test_printed_model_is_a_dew_point_depression_rule() -> None:
    """Known property of Eq. 2 as printed: wet = rain or 0 < DPD ≤ DPDc (docs/sim.md)."""
    rng = np.random.default_rng(0)
    frame = weather(2000, t=rng.uniform(1, 35, 2000), u=rng.uniform(40, 99.9, 2000),
                    vt=rng.uniform(0, 30, 2000), rr=rng.choice([0.0, 0.5], 2000))  # fmt: skip
    depression = frame["t"] - dew_point(frame["t"], frame["u"])
    rule = (depression <= 1.85) | (frame["rr"] > 0)
    np.testing.assert_array_equal(simulate_hourly(frame)["sim_wet"] > 0, rule)


def test_saturated_air_without_rain_is_dry_as_printed() -> None:
    """Known limit of Eq. 3: DPD = 0 gives no dewfall."""
    assert simulate_hourly(weather(u=100.0))["sim_wet"].sum() == 0


def test_no_wetness_at_or_below_freezing() -> None:
    """Eq. 2 only holds above 0 °C."""
    assert simulate_hourly(weather(t=0.0, u=95.0, rr=1.0))["sim_wet"].sum() == 0


def test_rain_is_limited_by_the_capacity() -> None:
    """LW never exceeds 0.6 mm."""
    for params in (LeafParams(), BUDGET):
        assert simulate_hourly(weather(rr=10.0), params)["sim_water"].max() == 0.6


def test_printed_model_has_no_memory_and_the_budget_has() -> None:
    """One rainy hour wets only itself, unless water is carried over."""
    frame = weather(rr=np.r_[10.0, np.zeros(23)])
    assert simulate_hourly(frame)["sim_wet"].sum() == 1
    simulated = simulate_hourly(frame, BUDGET)
    loss = evaporation(frame)[0]
    # Four steps of rain fill the leaf; LW > 0 for ceil(0.6 / E) − 1 steps afterwards.
    steps = min(math.ceil(0.6 / loss) - 1, 23 * 4)
    assert simulated["sim_wet"].iloc[1:].sum() == pytest.approx(steps / 4)


def test_budget_crosses_midnight_but_not_gaps() -> None:
    """Evening rain keeps the next morning wet, unless hours are missing in between."""
    frame = weather(48, rr=np.r_[np.zeros(23), 5.0, np.zeros(24)])
    assert simulation_features(frame, BUDGET)["sim_start_water"].iloc[1] > 0
    gap = frame.drop(index=24)
    assert simulate_hourly(gap, BUDGET)["sim_start"].loc[25] == 0
    frame.loc[24, "u"] = np.nan
    simulated = simulate_hourly(frame, BUDGET)
    assert np.isnan(simulated["sim_wet"].loc[24])
    assert simulated["sim_start"].loc[25] == 0


def test_stations_are_independent_and_row_order_does_not_matter() -> None:
    """A wet station does not wet the next one, and shuffled rows give the same values."""
    both = pd.concat([weather(rr=5.0), weather().assign(station_id="s2")], ignore_index=True)
    simulated = simulate_hourly(both, BUDGET)
    assert simulated["sim_water"].iloc[24:].eq(0).all()
    shuffled = both.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(simulate_hourly(shuffled, BUDGET).sort_index(), simulated)


def test_calm_air_is_finite() -> None:
    """Without wind rB is infinite: no convection, no evaporation, but finite values."""
    calm = weather(1, u=92.0, vt=0.0)
    assert 0 < dewfall(calm)[0] < dewfall(weather(1, u=92.0))[0]
    assert evaporation(calm)[0] == 0


def test_days_with_few_hours_are_nan() -> None:
    """19 simulated hours give NaN features, 20 give values."""
    frame = weather(rr=1.0)
    frame.loc[:3, "t"] = np.nan
    assert simulation_features(frame)["sim_wet_hours"].notna().all()
    frame.loc[4, "t"] = np.nan
    assert simulation_features(frame)[list(SIMULATION_FEATURES)].isna().all(axis=None)


def test_target_is_never_read() -> None:
    """Changing ``h`` changes nothing."""
    wet, dry = simulation_features(weather(h=1.0)), simulation_features(weather(h=0.0))
    pd.testing.assert_frame_equal(wet, dry)


@pytest.mark.parametrize(
    "bad",
    [
        {"capacity": 0.0},
        {"psychrometric": 0.0},
        {"critical_dpd": -1.0},
        {"max_wet_fraction": 1.2},
        {"canopy_height": 0.3},
        {"displacement_ratio": 0.95},
    ],
)
def test_invalid_parameters_are_rejected(bad: dict[str, float]) -> None:
    """Parameters without physical meaning raise."""
    with pytest.raises(ValueError):
        LeafParams(**bad)
