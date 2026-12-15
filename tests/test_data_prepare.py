"""Tests of the common data contract: cleaning, sensor flags, regime and masks (DEC-052)."""

import numpy as np
import pandas as pd
import pytest

from leafwet.config import DataConfig, DataOptions
from leafwet.data.bundle import DataBundle
from leafwet.data.cleaning import CleaningRules, clean_bundle
from leafwet.data.prepare import (
    REGIME_COLUMN,
    add_regime_column,
    days_in,
    main_subset,
    mask_targets,
    prepare_inputs,
    prepare_training,
    regime_hidden,
    strip_targets,
)
from leafwet.data.sensor import SensorRules, sensor_flags

STATIONS = pd.DataFrame(
    {"station_id": ["s1", "s2"], "latitude": [45.0, 46.0], "longitude": [2.0, 3.0],
     "altitude": [100, 200], "name": ["S1", "S2"]}
)  # fmt: skip
"""Two stations."""


def make_bundle(days: pd.DatetimeIndex, stations: tuple[str, ...] = ("s1",)) -> DataBundle:
    """Consistent bundle: hourly h = 0.5 every hour, dh = 12 h, mild weather.

    Args:
        days: Days of every station.
        stations: Station identifiers.

    Returns:
        The bundle.
    """
    daily_parts, hourly_parts = [], []
    for station in stations:
        daily_parts.append(
            pd.DataFrame(
                {
                    "station_id": station,
                    "date": days,
                    "dh": 12.0,
                    "u9": 6.0,
                    "v": 2.0,
                    "par": 1000.0,
                    "etpp": 3.0,
                    "rg": 1500.0,
                    "rr": 0.0,
                }
            )  # fmt: skip
        )
        hours = pd.DataFrame(
            {
                "station_id": station,
                "date": np.repeat(days, 24),
                "heure": np.tile(np.arange(1, 25), len(days)),
                "h": 0.5,
                "t": 10.0,
                "u": 80.0,
                "u8": 0.3,
                "u9": 0.2,
                "rr": 0.0,
                "rg": 50.0,
                "vt": 5.0,
            }
        )
        hours["hour_start"] = hours["date"] + pd.to_timedelta(hours["heure"] - 1, unit="h")
        hourly_parts.append(hours)
    stations_frame = STATIONS[STATIONS["station_id"].isin(stations)].reset_index(drop=True)
    return DataBundle(
        pd.concat(daily_parts, ignore_index=True),
        pd.concat(hourly_parts, ignore_index=True),
        stations_frame,
    )


RULES = CleaningRules.from_config(DataConfig())
"""Cleaning rules of the committed data configuration."""


def test_impossible_values_become_nan_and_overshoots_are_clipped() -> None:
    """One impossible value → NaN; rounding overshoots → clipped; u8 + u9 capped at 1."""
    bundle = make_bundle(pd.date_range("2020-01-01", periods=3))
    bundle.daily.loc[0, "v"] = 30.0
    bundle.daily.loc[1, ["dh", "u9"]] = [24.1, 24.4]
    bundle.hourly.loc[5, ["u8", "u9"]] = [0.6, 0.5]
    cleaned = clean_bundle(bundle, RULES)
    daily, hourly = cleaned.bundle.daily, cleaned.bundle.hourly
    assert np.isnan(daily.loc[0, "v"]) and daily.loc[0, "u9"] == 6.0
    assert daily.loc[1, "dh"] == 24.0 and daily.loc[1, "u9"] == 24.0
    assert hourly.loc[5, "u8"] + hourly.loc[5, "u9"] == pytest.approx(1.0)
    assert hourly.loc[5, "u9"] == 0.5
    assert cleaned.corrupted.empty and len(cleaned.impossible) == 1


def test_day_with_several_impossible_variables_is_corrupted() -> None:
    """Two impossible variables on one day blank all its inputs but keep its targets."""
    bundle = make_bundle(pd.date_range("2020-01-01", periods=2))
    bundle.daily.loc[0, "v"] = 30.0
    bundle.hourly.loc[3, "rr"] = 218.4
    cleaned = clean_bundle(bundle, RULES)
    daily, hourly = cleaned.bundle.daily, cleaned.bundle.hourly
    assert len(cleaned.corrupted) == 1
    assert daily.loc[0, ["u9", "par", "rr"]].isna().all() and daily.loc[0, "dh"] == 12.0
    first_day = hourly["date"] == pd.Timestamp("2020-01-01")
    assert hourly.loc[first_day, "t"].isna().all() and (hourly.loc[first_day, "h"] == 0.5).all()
    assert daily.loc[1, ["u9", "par"]].notna().all()


def test_cleaning_rules_validate_ranges() -> None:
    """A clipping range must have two ordered bounds."""
    with pytest.raises(ValueError, match="daily_clip.dh"):
        CleaningRules.from_config(DataConfig(daily_clip={"dh": (24.0, 0.0)}))


def test_sensor_flags_use_civil_day_rain_and_complete_days() -> None:
    """Zero runs, dry rainy days (civil-day rain) and |Σh − dh| mismatches are flagged."""
    days = pd.date_range("2020-01-01", periods=4)
    bundle = make_bundle(days)
    bundle.daily.loc[2, "dh"] = 20.0
    bundle.daily.loc[3, ["dh", "rr"]] = [0.0, 0.0]
    last_day = bundle.hourly["date"] == days[-1]
    bundle.hourly.loc[last_day, ["h", "rr"]] = [0.0, 1.0]
    flags = sensor_flags(bundle, SensorRules()).set_index("date")
    assert flags.loc[days[2], "sum_mismatch"] and not flags.loc[days[0], "any_flag"]
    assert flags.loc[days[3], "dry_rainy_day"]
    assert flags["any_flag"].sum() == 2


def test_regime_variants() -> None:
    """Each variant hides its own days and adds the indicator only when it uses one."""
    dates = pd.Series(pd.to_datetime(["2018-06-30", "2018-07-01", "2019-01-01", "2024-05-01"]))
    assert regime_hidden(dates, "drop_pre").tolist() == [True, False, False, False]
    assert regime_hidden(dates, "drop_2018").tolist() == [True, True, False, False]
    assert not regime_hidden(dates, "indicator").any() and not regime_hidden(dates, "none").any()
    bundle = make_bundle(pd.DatetimeIndex(dates))
    assert add_regime_column(bundle, "indicator").daily[REGIME_COLUMN].tolist() == [0, 1, 1, 1]
    assert add_regime_column(bundle, "drop_2018").daily[REGIME_COLUMN].tolist() == [0, 0, 1, 1]
    assert REGIME_COLUMN not in add_regime_column(bundle, "drop_pre").daily


def test_prepare_training_hides_flagged_and_regime_days() -> None:
    """Hidden = flagged days + pre-regime days; flagged = sensor flags + corrupted days."""
    days = pd.date_range("2018-06-29", periods=4)
    bundle = make_bundle(days)
    bundle.daily.loc[3, "dh"] = 20.0
    prepared = prepare_training(bundle, DataConfig(), DataOptions(regime="drop_pre"))
    assert days_in(bundle.daily, prepared.flagged).tolist() == [False, False, False, True]
    assert days_in(bundle.daily, prepared.hidden).tolist() == [True, True, False, True]
    kept = prepare_training(bundle, DataConfig(), DataOptions(regime="none", drop_flagged=False))
    assert kept.hidden.empty


def test_mask_targets_keeps_inputs_and_hides_hours_without_dh() -> None:
    """Masking only touches dh and h; h is hidden on every day whose dh is unknown."""
    days = pd.date_range("2020-01-01", periods=3)
    bundle = make_bundle(days)
    bundle.daily.loc[2, "dh"] = np.nan
    masked = mask_targets(bundle, np.array([True, False, False]))
    assert masked.daily["dh"].isna().tolist() == [True, False, True]
    assert masked.daily["u9"].notna().all() and masked.hourly["t"].notna().all()
    h_known = masked.hourly.groupby("date")["h"].count()
    assert h_known.tolist() == [0, 24, 0]
    assert bundle.daily.loc[0, "dh"] == 12.0  # the input bundle is untouched
    stripped = strip_targets(bundle)
    assert stripped.daily["dh"].isna().all() and stripped.hourly["h"].isna().all()


def test_main_subset_is_clean_days_from_2019() -> None:
    """Main subset = years ≥ 2019 minus flagged days."""
    days = pd.DatetimeIndex(["2018-12-31", "2019-01-01", "2019-01-02"])
    bundle = make_bundle(days)
    flagged = pd.MultiIndex.from_tuples([("s1", pd.Timestamp("2019-01-02"))])
    assert main_subset(bundle.daily, flagged).tolist() == [False, True, False]


def test_preparation_is_the_same_per_station_and_together() -> None:
    """No statistic crosses stations: preparing two stations together equals one by one."""
    days = pd.date_range("2018-06-25", periods=10)
    bundle = make_bundle(days, stations=("s1", "s2"))
    bundle.daily.loc[3, "v"] = 40.0
    bundle.daily.loc[12, "dh"] = 0.0
    options = DataOptions(regime="indicator")
    together = prepare_training(bundle, DataConfig(), options)
    for station in ("s1", "s2"):
        alone = prepare_training(bundle.filter(stations=[station]), DataConfig(), options)
        part = together.bundle.filter(stations=[station])
        pd.testing.assert_frame_equal(part.daily, alone.bundle.daily)
        pd.testing.assert_frame_equal(part.hourly, alone.bundle.hourly)
        mine = [key for key in together.hidden if key[0] == station]
        assert sorted(mine) == sorted(alone.hidden)


def test_prepare_inputs_matches_training_inputs() -> None:
    """The inputs of fit and of predict are cleaned the same way, regime column included."""
    bundle = make_bundle(pd.date_range("2018-06-30", periods=3))
    bundle.daily.loc[0, "par"] = 5000.0
    options = DataOptions(regime="indicator")
    inputs = prepare_inputs(bundle, DataConfig(), options)
    training = prepare_training(bundle, DataConfig(), options)
    pd.testing.assert_frame_equal(inputs.daily, training.bundle.daily)


def test_unknown_regime_is_rejected() -> None:
    """A typo in the regime name fails loudly."""
    bundle = make_bundle(pd.date_range("2020-01-01", periods=2))
    with pytest.raises(ValueError, match="regime"):
        prepare_inputs(bundle, DataConfig(), DataOptions(regime="drop-pre"))
