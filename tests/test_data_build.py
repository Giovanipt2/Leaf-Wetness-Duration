"""Tests of the configurable feature table (DEC-054): options, 20-hour rule, lags, night windows."""

import numpy as np
import pandas as pd
import pytest

from leafwet.config import ConfigError
from leafwet.data.build import (
    FeatureOptions,
    build_features,
    extraterrestrial_radiation,
    night_window_features,
)
from leafwet.data.bundle import DataBundle

STATIONS = pd.DataFrame(
    {"station_id": ["s1"], "latitude": [45.0], "longitude": [0.0], "altitude": [100],
     "name": ["S1"]}
)  # fmt: skip
"""One station on the Greenwich meridian (solar noon at 12 h UTC)."""


def make_bundle(days: pd.DatetimeIndex, humidity: float = 80.0) -> DataBundle:
    """Bundle of one station with constant weather.

    Args:
        days: Days (gaps allowed).
        humidity: Hourly relative humidity (%).

    Returns:
        The bundle.
    """
    daily = pd.DataFrame(
        {"station_id": "s1", "date": days, "dh": 5.0, "tn": 5.0, "tx": 15.0, "i1n": 3.0,
         "um": 80.0, "un": 60.0, "ux": 95.0, "u9": 4.0, "rr": 1.0, "rg": 1500.0}
    )  # fmt: skip
    hourly = pd.DataFrame(
        {
            "station_id": "s1",
            "date": np.repeat(days, 24),
            "heure": np.tile(np.arange(1, 25), len(days)),
            "h": 0.2,
            "t": 10.0,
            "u": humidity,
            "rr": 0.0,
            "rg": np.tile(np.r_[np.zeros(7), np.full(10, 80.0), np.zeros(7)], len(days)),
            "vt": 3.6,
        }
    )
    hourly["hour_start"] = hourly["date"] + pd.to_timedelta(hourly["heure"] - 1, unit="h")
    return DataBundle(daily, hourly, STATIONS)


def test_defaults_give_raw_physics_calendar_lags_and_smoothing() -> None:
    """Default options: raw inputs, site, physics, calendar, two lag days, smoothing."""
    table = build_features(make_bundle(pd.date_range("2020-01-01", periods=5)), FeatureOptions())
    assert {"u9", "latitude", "rh90_hours_night", "rad_cooling", "doy_sin", "day_length"} <= set(
        table.columns
    )
    assert {"u9_lag1", "u9_lag2", "rain_hours_lag2", "rr_ewm_prev"} <= set(table.columns)
    assert not {"u9_lag3", "prevnight_cooling", "clearness"} & set(table.columns)
    assert len(table) == 5 and "dh" not in table


def test_ablation_options_remove_their_blocks() -> None:
    """Raw-only options keep the daily inputs and nothing engineered."""
    options = FeatureOptions(physics=False, calendar=False, site=False, lag_days=0, smoothing=False)
    table = build_features(make_bundle(pd.date_range("2020-01-01", periods=3)), options)
    assert set(table.columns) == {"tn", "tx", "i1n", "um", "un", "ux", "u9", "rr", "rg"}


def test_hourly_features_need_twenty_valid_hours_per_input() -> None:
    """A day with 19 valid humidity hours loses its humidity features, not its rain features."""
    bundle = make_bundle(pd.date_range("2020-01-01", periods=2))
    first_day = bundle.hourly.index[:24]
    bundle.hourly.loc[first_day[:5], "u"] = np.nan
    table = build_features(bundle, FeatureOptions())
    assert np.isnan(table.loc[0, "rh90_hours_night"]) and np.isnan(table.loc[0, "dpd_min"])
    assert table.loc[0, "rain_hours"] == 0 and table.loc[1, "rh90_hours_night"] == 0


def test_lags_never_cross_a_gap() -> None:
    """The day after a missing day has no D−1 lag but keeps its D−2 lag."""
    days = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-04"])
    table = build_features(make_bundle(days), FeatureOptions(lag_days=2))
    assert np.isnan(table.loc[2, "u9_lag1"]) and table.loc[2, "u9_lag2"] == 4.0


def test_night_windows_follow_the_definition() -> None:
    """Fixed windows: previous night 18 h (D−1) → 12 h (D), next night 18 h → 24 h of D."""
    days = pd.date_range("2020-01-01", periods=3)
    bundle = make_bundle(days)
    previous_evening = (bundle.hourly["date"] == days[0]) & (bundle.hourly["heure"] >= 19)
    bundle.hourly.loc[previous_evening, "rr"] = 1.0
    windows = night_window_features(bundle, "fixed")
    assert windows.loc[1, "prevnight_rain"] == 6.0 and windows.loc[0, "nextnight_rain"] == 6.0
    assert windows.loc[2, "prevnight_rain"] == 0.0
    assert np.isnan(windows.loc[0, "prevnight_rain"])  # D−1 absent: incomplete window
    assert windows.loc[1, "prevnight_rh90_hours"] == 0.0


def test_astronomical_windows_count_humid_night_hours() -> None:
    """With saturated air every hour of the window is humid; the window is ~night + 4 h."""
    days = pd.date_range("2020-06-20", periods=3)
    windows = night_window_features(make_bundle(days, humidity=96.0), "astronomical")
    hours = windows.loc[1, "prevnight_rh90_hours"]
    assert 11 <= hours <= 14  # June night at 45° N ≈ 8.5 h, plus 4 h of morning drying


def test_extra_physics_and_clearness() -> None:
    """Ranges are differences; extraterrestrial radiation is ~4,000 J/cm² at 45° N in June."""
    radiation = extraterrestrial_radiation(np.array([45.0]), np.array([172]))
    assert 4000 < radiation[0] < 4400
    table = build_features(
        make_bundle(pd.date_range("2020-06-20", periods=2)), FeatureOptions(extra_physics=True)
    )
    assert (table["tx_minus_tn"] == 10.0).all() and (table["ux_minus_un"] == 35.0).all()
    assert 0.3 < table.loc[0, "clearness"] < 0.4


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"lag_days": 4}, "lag_days"),
        ({"ewm_alpha": 0.0}, "ewm_alpha"),
        ({"night_windows": "astro"}, "night_windows"),
        ({"lags": 2}, "unknown keys"),
    ],
)
def test_invalid_options_are_refused(params: dict, message: str) -> None:
    """Typos and out-of-range values fail loudly."""
    with pytest.raises(ConfigError, match=message):
        FeatureOptions.from_params(params)


def test_features_do_not_read_the_targets() -> None:
    """Masking dh and h does not change any feature."""
    bundle = make_bundle(pd.date_range("2020-01-01", periods=4))
    options = FeatureOptions(night_windows="astronomical", extra_physics=True)
    masked = DataBundle(
        bundle.daily.assign(dh=np.nan), bundle.hourly.assign(h=np.nan), bundle.stations
    )
    pd.testing.assert_frame_equal(build_features(bundle, options), build_features(masked, options))


def test_lead_day_reads_the_next_day_of_the_same_station() -> None:
    """lead_days = 1 adds D+1's inputs (NaN on the last day) and the night D→D+1."""
    days = pd.date_range("2020-01-01", periods=3)
    bundle = make_bundle(days)
    bundle.daily["u9"] = [1.0, 2.0, 3.0]
    options = FeatureOptions(lead_days=1, night_windows="fixed")
    table = build_features(bundle, options)
    assert table["u9_lead1"].tolist()[:2] == [2.0, 3.0] and np.isnan(table.loc[2, "u9_lead1"])
    nights = night_window_features(bundle, "fixed")
    assert table.loc[0, "prevnight_rain_lead1"] == nights.loc[1, "prevnight_rain"]
    with pytest.raises(ConfigError, match="lead_days"):
        FeatureOptions.from_params({"lead_days": 2})
