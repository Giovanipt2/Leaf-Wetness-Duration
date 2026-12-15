"""Tests of the deterministic leaf wetness simulator: each physical mechanism on a known case."""

import numpy as np
import pandas as pd
import pytest

from leafwet.data.simulation import (
    SIMULATION_FEATURES,
    LeafParams,
    simulate_hourly,
    simulation_features,
    vapour_flux,
)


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
         "hour_start": start, "t": 15.0, "i5": 15.0, "u": 60.0, "rr": 0.0, "vt": 3.6}
    )  # fmt: skip
    return frame.assign(**columns)


def test_dry_weather_stays_dry() -> None:
    """Without rain or condensation the leaf is never wet."""
    assert simulation_features(weather())["sim_wet_hours"].tolist() == [0.0]


def test_dew_needs_a_leaf_colder_than_the_dew_point() -> None:
    """The same humid air wets a radiatively cooled leaf but not a leaf at air temperature."""
    assert simulate_hourly(weather(u=90.0))["sim_wet"].sum() == 0
    cooled = simulate_hourly(weather(u=90.0, i5=12.0))
    assert (cooled["sim_flux"] < 0).all()
    assert cooled["sim_wet"].iloc[1:].eq(1).all()


def test_rain_fills_to_capacity_then_dries_exactly() -> None:
    """Rain is capped by the capacity; the drying time is (capacity − wet film) / flux."""
    params = LeafParams()
    frame = weather(rr=np.r_[10.0, np.zeros(23)])
    simulated = simulate_hourly(frame, params)
    assert simulated["sim_water"].iloc[0] == params.capacity
    flux = vapour_flux(frame, params)[0]
    expected = (params.capacity - params.wet_film) / flux
    assert simulated["sim_wet"].iloc[1:].sum() == pytest.approx(expected)


def test_sun_and_wind_dry_faster() -> None:
    """A leaf heated by the sun, or in stronger wind, evaporates more."""
    base = vapour_flux(weather(1))[0]
    assert vapour_flux(weather(1, i5=20.0))[0] > base
    assert vapour_flux(weather(1, vt=4 * 3.6))[0] == pytest.approx(2 * base)


def test_film_crosses_midnight_but_not_gaps() -> None:
    """Evening rain keeps the next morning wet, unless hours are missing in between."""
    frame = weather(48, u=94.0, rr=np.r_[np.zeros(23), 5.0, np.zeros(24)])
    assert simulation_features(frame)["sim_start_water"].iloc[1] > 0
    gap = frame.drop(index=24)
    assert simulate_hourly(gap)["sim_start"].loc[25] == 0
    frame.loc[24, "u"] = np.nan
    simulated = simulate_hourly(frame)
    assert np.isnan(simulated["sim_wet"].loc[24])
    assert simulated["sim_start"].loc[25] == 0


def test_stations_are_independent_and_row_order_does_not_matter() -> None:
    """A wet station does not wet the next one, and shuffled rows give the same values."""
    both = pd.concat(
        [weather(u=94.0, rr=5.0), weather(u=94.0).assign(station_id="s2")], ignore_index=True
    )
    simulated = simulate_hourly(both)
    assert simulated["sim_water"].iloc[24:].eq(0).all()
    shuffled = both.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(simulate_hourly(shuffled).sort_index(), simulated)


def test_missing_surface_temperature_falls_back_to_air() -> None:
    """Without ``i5`` the leaf is at air temperature."""
    expected = vapour_flux(weather())
    np.testing.assert_allclose(vapour_flux(weather(i5=np.nan)), expected)
    np.testing.assert_allclose(vapour_flux(weather().drop(columns="i5")), expected)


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
    "bad", [{"wet_film": 1.0}, {"conductance": 0.0}, {"min_wind": 0.0}, {"surface_activity": 1.2}]
)
def test_invalid_constants_are_rejected(bad: dict[str, float]) -> None:
    """Constants without physical meaning raise."""
    with pytest.raises(ValueError):
        LeafParams(**bad)
