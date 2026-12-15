"""Tests of the EDA computations that drive decisions (alignment, flags, spells, redundancy)."""

import numpy as np
import pandas as pd

from leafwet import eda
from leafwet.data.bundle import DataBundle


def bundle_with(daily: pd.DataFrame, hourly: pd.DataFrame) -> DataBundle:
    """Wrap frames into a bundle with one station.

    Args:
        daily: Daily frame.
        hourly: Hourly frame.

    Returns:
        The bundle.
    """
    stations = pd.DataFrame({"station_id": ["s1"], "latitude": [45.0], "longitude": [2.0],
                             "altitude": [100], "name": ["S1"]})  # fmt: skip
    return DataBundle(daily, hourly, stations)


def hourly_for(days: pd.DatetimeIndex, wetness: np.ndarray) -> pd.DataFrame:
    """Hourly frame of one station with a given ``h`` series.

    Args:
        days: Consecutive days.
        wetness: One ``h`` value per hour.

    Returns:
        Hourly frame.
    """
    hours = np.tile(np.arange(1, 25), len(days))
    dates = np.repeat(days, 24)
    frame = pd.DataFrame({"station_id": "s1", "date": dates, "heure": hours, "h": wetness})
    frame["hour_start"] = frame["date"] + pd.to_timedelta(frame["heure"] - 1, unit="h")
    frame["rr"] = 0.0
    return frame


def test_day_alignment_finds_the_right_window() -> None:
    """When dh is the sum of h of the same day, shift 0 has zero error."""
    days = pd.date_range("2023-01-01", periods=5)
    wetness = np.random.default_rng(0).uniform(0, 1, 24 * len(days))
    hourly = hourly_for(days, wetness)
    dh = hourly.groupby("date")["h"].sum().to_numpy()
    daily = pd.DataFrame({"station_id": "s1", "date": days, "dh": dh})
    table = eda.day_alignment(bundle_with(daily, hourly), "h", "dh", shifts=(-1, 0, 1))
    assert table["mae"].idxmin() == 0 and table.loc[0, "mae"] < 1e-9


def test_sensor_flags() -> None:
    """Sensor flags follow D-clean-sensor.

    Constant non-zero runs and dry days with civil-day rain are flagged; zero runs only when long;
    the 06–06 daily rain and ``wet_dry_day`` do not drive ``any_flag``.
    """
    days = pd.date_range("2023-01-01", periods=10)
    daily = pd.DataFrame(
        {
            "station_id": "s1",
            "date": days,
            "dh": [5.0] * 7 + [13.0, 0.0, 0.0],
            "rr": [0.0] * 8 + [10.0, 0.0],
            "un": [80.0] * 7 + [30.0, 80.0, 80.0],
        }
    )
    hourly = hourly_for(days, np.zeros(24 * len(days)))
    hourly.loc[hourly["date"] == days[-1], "rr"] = 1.0
    hourly.loc[hourly.index[24 * 7 : 24 * 7 + 13], "h"] = 1.0
    flags = eda.sensor_flags(bundle_with(daily, hourly)).set_index("date")
    assert flags["constant_run"].iloc[:7].all() and not flags["constant_run"].iloc[7:].any()
    assert not flags["long_zero_run"].any()
    assert flags.loc[days[-1], "dry_rainy_day"] and not flags.loc[days[-2], "dry_rainy_day"]
    assert flags.loc[days[7], "wet_dry_day"] and not flags.loc[days[7], "any_flag"]


def test_wet_spells_cross_midnight() -> None:
    """A spell from 22:00 to 02:00 is one 4-hour spell crossing midnight."""
    days = pd.date_range("2023-01-01", periods=2)
    wetness = np.zeros(48)
    wetness[22:26] = 1.0
    spells = eda.wet_spells(hourly_for(days, wetness))
    assert len(spells) == 1
    assert spells.loc[0, "length_h"] == 4 and spells.loc[0, "crosses_midnight"]


def test_redundancy_clusters_group_monotone_copies() -> None:
    """Monotone transforms of the same variable are clustered; independent noise is not."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    features = pd.DataFrame({"a": x, "b": np.exp(x), "c": rng.normal(size=500)})
    assert eda.redundancy_clusters(features) == [["a", "b"]]


def test_binned_medians_are_monotone_for_a_monotone_relation() -> None:
    """The target median rises with the feature when y = 2x."""
    x = pd.Series(np.linspace(0, 1, 1000))
    table = eda.binned_medians(x, 2 * x, n_bins=10)
    assert len(table) == 10 and table["median"].is_monotonic_increasing


def daily_frame(days: pd.DatetimeIndex, **columns: object) -> pd.DataFrame:
    """Daily frame of station ``s1``.

    Args:
        days: Days.
        **columns: Daily columns.

    Returns:
        Daily frame.
    """
    return pd.DataFrame({"station_id": "s1", "date": days, **columns})


def test_missing_runs_skip_held_out_years() -> None:
    """Days of a skipped year are not gaps and break a run."""
    days = pd.date_range("2023-12-30", "2025-01-03")
    dh = np.where(days.year == 2024, np.nan, 1.0)
    dh[1] = np.nan
    daily = daily_frame(days, dh=dh)
    assert len(eda.missing_runs(daily, "dh")) == 1
    runs = eda.missing_runs(daily, "dh", skip_years={2024})
    assert runs["length_days"].tolist() == [1]


def test_hourly_completeness_and_missing_target() -> None:
    """A day with 20 of 24 hours is in the 20–23 class; a missing dh with 20 hours is counted."""
    days = pd.date_range("2023-01-01", periods=2)
    hourly = hourly_for(days, np.ones(48))
    hourly.loc[hourly.index[24:28], "h"] = np.nan
    daily = daily_frame(days, dh=[24.0, np.nan])
    table = eda.hourly_completeness(bundle_with(daily, hourly), ["h"])
    assert table.loc["h", "pct_24"] == 50 and table.loc["h", "pct_20_23"] == 50
    counts = eda.missing_target_with_hours(bundle_with(daily, hourly))
    assert counts == {"dh_missing": 1, "with_enough_hourly_h": 1}


def test_outside_range_rows() -> None:
    """Only the out-of-range value is listed, with its keys."""
    daily = daily_frame(pd.date_range("2023-01-01", periods=3), v=[2.0, 20.0, 3.0])
    rows = eda.outside_range_rows(daily, {"v": (0, 15)}, ["station_id", "date"])
    assert len(rows) == 1 and rows.loc[0, "value"] == 20.0 and rows.loc[0, "variable"] == "v"


def test_window_alignment_finds_shifted_minimum() -> None:
    """A daily minimum over 18 h (D − 1) → 18 h (D) is best matched by the −6 h shift."""
    days = pd.date_range("2023-01-01", periods=6)
    hourly = hourly_for(days, np.zeros(24 * len(days)))
    hourly["t"] = np.random.default_rng(0).normal(size=len(hourly))
    window_day = (hourly["hour_start"] + pd.Timedelta(hours=6)).dt.floor("D")
    tn = hourly.groupby(window_day)["t"].min().reindex(days)
    daily = daily_frame(days, tn=tn.to_numpy())
    table = eda.window_alignment(daily, hourly, {"tn": ("t", "min")}, shifts=(-6, 0, 6))
    assert table.loc["tn", "best_shift"] == -6 and table.loc["tn", -6] < 1e-9


def test_radiation_timing_reads_the_peak_hour() -> None:
    """The peak heure and the first daylight heure come from the mean June profile."""
    days = pd.date_range("2023-06-01", periods=3)
    hourly = hourly_for(days, np.zeros(72))
    profile = np.clip(300 - 40 * np.abs(np.arange(1, 25) - 13), 0, None)
    hourly["rg"] = np.tile(profile, 3)
    daily = daily_frame(days, dh=[1.0, 1.0, 1.0])
    table = eda.radiation_timing(bundle_with(daily, hourly))
    assert table.loc["s1", "peak_heure"] == 13 and table.loc["s1", "first_daylight_heure"] == 6
    assert abs(table.loc["s1", "solar_noon_utc"] - (12 - 2 / 15)) < 1e-9


def test_hour_codes_and_no_rain_code() -> None:
    """Decimal hours on a 0.1 grid are detected; irrx = 0 marks the days without rain."""
    daily = daily_frame(
        pd.date_range("2023-01-01", periods=4),
        itn=[5.3, 6.0, 4.7, 23.9],
        rr=[0.0, 0.0, 0.5, 3.0],
        irrx=[0.0, 0.0, 14.2, 9.1],
    )
    table = eda.hour_code_summary(daily, ["itn"])
    assert table.loc["itn", "pct_on_tenths"] == 100 and table.loc["itn", "pct_non_integer"] == 75
    codes = eda.no_rain_code(daily)
    assert codes["rr = 0"] == 1.0 and codes["rr >= 1"] == 0.0


def test_zero_run_sensitivity_counts_long_runs() -> None:
    """A 20-day zero run is counted for the 14- and 20-day thresholds, not for 30."""
    days = pd.date_range("2023-01-01", periods=40)
    dh = np.r_[np.zeros(20), np.ones(20)]
    daily = daily_frame(days, dh=dh, u9=np.r_[np.full(20, 6.0), np.zeros(20)])
    table = eda.zero_run_sensitivity(daily, lengths=(14, 20, 30))
    assert table.loc[14, "pct_days"] == 50 and table.loc[30, "pct_days"] == 0
    assert table.loc[20, "u9_mean_in_runs"] == 6.0


def test_explained_by_means_and_group_fits() -> None:
    """Pure group effects are fully explained; exact lines are recovered per group."""
    group = pd.Series(["a", "a", "b", "b"])
    values = pd.Series([1.0, 1.0, 3.0, 3.0])
    assert eda.explained_by_means(values, {"group": [group]})["group"] == 1.0
    daily = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "y": [1.0, 3.0, 0.0, -1.0]})
    fits = eda.linear_fit_by_group(daily, "x", "y", group)
    assert np.isclose(fits.loc["a", "slope"], 2) and np.isclose(fits.loc["b", "intercept"], 0)


def test_bias_spatial_correlation_detects_a_smooth_field() -> None:
    """A bias that grows with longitude is predicted by the neighbours."""
    ids = [f"s{i}" for i in range(8)]
    stations = pd.DataFrame({"station_id": ids, "latitude": 45.0, "longitude": np.arange(8.0)})
    bias = pd.Series(np.arange(8.0), index=ids)
    result = eda.bias_spatial_correlation(bias, stations)
    assert result["n_stations"] == 8 and result["spearman_idw"] > 0.9


def test_regime_residuals_find_a_step() -> None:
    """A +2 h step in dh not explained by u9 shows in the residual by year and by station."""
    days = pd.date_range("2017-01-01", "2019-12-31")
    u9 = np.random.default_rng(0).uniform(0, 24, len(days))
    dh = 0.5 * u9 + np.where(days >= eda.REGIME_START, 2.0, 0.0)
    daily = daily_frame(days, dh=dh, u9=u9)
    residual = eda.ols_residual(daily, ["u9"])
    shift = eda.regime_shift_by_station(daily, residual)
    assert abs(shift["s1"] - 2.0) < 0.05
    yearly = eda.period_anomaly(daily, residual, "Y")
    assert yearly.iloc[0] < 0 < yearly.iloc[-1]
    anomalies = eda.yearly_anomalies(daily, ["dh"])
    assert anomalies.loc[2019, "dh"] > anomalies.loc[2017, "dh"]


def test_hourly_target_resolution() -> None:
    """Fractional values, distinct fractions and full hours are counted per year."""
    days = pd.date_range("2023-01-01", periods=1)
    wetness = np.r_[np.full(12, 0.0), np.full(6, 1.0), np.full(3, 0.3), np.full(3, 0.7)]
    table = eda.hourly_target_resolution(hourly_for(days, wetness))
    assert table.loc[2023, "pct_fractional"] == 25 and table.loc[2023, "n_distinct_fractions"] == 2
    assert table.loc[2023, "pct_h_equal_1"] == 25


def test_daily_anomaly_correlation_finds_the_lag() -> None:
    """When dh follows u9 of the previous day, the lag-1 correlation is the strongest."""
    days = pd.date_range("2023-01-01", periods=400)
    u9 = np.random.default_rng(0).normal(size=len(days))
    dh = np.r_[0.0, u9[:-1]]
    daily = daily_frame(days, dh=dh, u9=u9)
    table = eda.daily_anomaly_correlation(daily, drivers=["u9"], lags=(0, 1, 2))
    assert table["u9"].idxmax() == 1 and table.loc[1, "u9"] > 0.95


def test_regime_helpers_and_scores() -> None:
    """Indicator, row restriction, scores on the main subset and residual slopes."""
    days = pd.Series(pd.to_datetime(["2018-06-30", "2018-07-01", "2019-05-01", "2020-05-01"]))
    assert eda.regime_indicator(days).tolist() == [0, 1, 1, 1]
    daily = daily_frame(pd.DatetimeIndex(days), dh=[1.0, 2.0, 3.0, 4.0])
    bundle = bundle_with(daily, hourly_for(pd.DatetimeIndex(days[:1]), np.zeros(24)))
    keep = np.array([False, True, True, True])
    kept_bundle, kept = eda.restrict_rows(bundle, pd.DataFrame({"x": [0, 1, 2, 3]}), keep)
    assert len(kept_bundle.daily) == 3 and kept["x"].tolist() == [1, 2, 3]
    oof = pd.DataFrame(
        {"station_id": "s1", "date": days, "dh_true": [1.0, 2.0, 3.0, 4.0],
         "dh_pred": [1.0, 2.0, 2.0, 2.0]}
    )  # fmt: skip
    flags = pd.DataFrame({"station_id": "s1", "date": days, "any_flag": [False] * 3 + [True]})
    scores = eda.score_table({"m": {"oof": oof}}, flags, {"s1": "1"})
    assert scores.loc["m", "bias_main"] == -1.0
    assert scores.loc["m", "cb_mae_all"] == 0.75 and scores.loc["m", "cb_mae_main"] == 1.0
    yearly = pd.DataFrame(
        {"station_id": "s1", "date": pd.to_datetime([f"{y}-06-01" for y in range(2019, 2024)]),
         "dh_true": np.arange(5.0), "dh_pred": 0.0}
    )  # fmt: skip
    assert np.isclose(eda.yearly_residual_slopes(yearly)["s1"], 1.0)
    clean = eda.clean_residuals(oof, flags)
    assert clean["residual"].tolist() == [0.0, 0.0, 1.0] and clean["year"].tolist()[-1] == 2019
