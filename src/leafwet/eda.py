"""Computations of the exploratory data analysis (notebooks/01_eda.ipynb, PROJECT_DEFINITION §7).

One section per part of the notebook; every function is pure (frames in, frames out) so the
notebook only calls, shows and plots. Training data only, through the guarded loader; from the
test folder only the station list and row counts per year are read (no statistics, DEC-030).

Parts: A structure (steps 1–3), B target (4–6), C space (7–8), D time (9–13),
E relationships and features (14–16).
"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Lasso
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, pacf

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_SUBDIR,
    DAILY_TARGET,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOUR_START_COLUMN,
    HOURLY_TARGET,
    RAW_DATE_COLUMN,
    STATION_COLUMN,
    STATIONS_FILE,
    TEST_SUBDIR,
)
from leafwet.data.engineered import dew_point
from leafwet.data.features import daily_features
from leafwet.data.splits import Folds
from leafwet.evaluation.metrics import PRED_COLUMN, TRUE_COLUMN, summarise
from leafwet.utils.paths import resolve_repo_path

GROUP_COLUMN = "climate"
"""Climate group column added to station-level tables."""

YEAR_COLUMN = "year"
"""Calendar year column."""

MONTH_COLUMN = "month"
"""Calendar month column."""

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}  # fmt: skip
"""Meteorological season of each month."""

QUANTILES = (0.01, 0.5, 0.99)
"""Quantiles shown in the variable summaries."""

DAILY_RANGES: dict[str, tuple[float, float]] = {
    "dh": (0, 24),
    "tm": (-40, 50),
    "tn": (-40, 50),
    "tx": (-40, 55),
    "um": (0, 100),
    "un": (0, 100),
    "ux": (0, 100),
    "u4": (0, 24),
    "u8": (0, 24),
    "u9": (0, 24),
    "rr": (0, 300),
    "rg": (0, 3600),
    "par": (0, 2500),
    "v": (0, 15),
    "vx": (0, 70),
    "etpp": (0, 15),
}
"""Physically plausible ranges of daily variables (inclusive; limits of D-clean-inputs)."""

HOURLY_RANGES: dict[str, tuple[float, float]] = {
    "h": (0, 1),
    "t": (-40, 50),
    "u": (0, 100),
    "u8": (0, 1),
    "u9": (0, 1),
    "rr": (0, 100),
    "rg": (0, 400),
    "vt": (0, 200),
    "vx": (0, 70),
}
"""Physically plausible ranges of hourly variables (inclusive; limits of D-clean-inputs)."""

SPIKE_STEP = {"t": 8.0, "u": 40.0}
"""Hour-to-hour jump considered a spike (°C, %)."""

WET_HOUR_THRESHOLD = 0.5
"""Hourly wetness fraction from which an hour counts as wet."""

CONSTANT_RUN_DAYS = 7
"""Consecutive identical non-zero ``dh`` values that make a constant run suspicious."""

ZERO_RUN_DAYS = 30
"""Consecutive ``dh`` = 0 days that make a zero run a sensor failure (D-clean-sensor)."""

ZERO_RUN_CANDIDATES = (14, 20, 30)
"""Zero-run lengths compared before choosing ``ZERO_RUN_DAYS``."""

SUMMER_MONTHS = (6, 7, 8)
"""Months in which long dry spells are plausible (mainland climate)."""

DRY_DAY_MIN_DH = 12.0
"""``dh`` considered high for a dry, sunny, dry-air day."""

DRY_DAY_MAX_UN = 40.0
"""Daily minimum humidity below which the air is dry (%)."""

RAINY_DAY_MIN_RR = 5.0
"""Civil-day rain (sum of the hourly ``rr``) from which a day is rainy (mm)."""

USED_FLAGS = ("constant_run", "long_zero_run", "dry_rainy_day", "sum_mismatch", "h_out_of_range")
"""Flags combined into ``any_flag`` (D-clean-sensor; ``wet_dry_day`` is shown but not used)."""

SUM_MISMATCH_HOURS = 2.0
"""|Σh − dh| above which daily and hourly targets disagree (hours)."""

FULL_DAY_HOURS = 24
"""Number of hours in a complete day."""

MIN_VALID_HOURS = 20
"""Valid hourly values a day needs for hourly-derived features (D-coverage)."""

WINDOW_SHIFTS = (-18, -12, -9, -6, -3, 0, 3, 6, 9, 12)
"""Window shifts (hours) tried when matching daily variables with hourly values."""

RADIATION_MONTH = 6
"""Month used to locate the daily radiation cycle (long days)."""

SUNRISE_RG = 5.0
"""Mean hourly radiation above which an hour counts as daylight (J/cm²)."""

SOLAR_NOON_UTC = 12.0
"""Solar noon at longitude 0 (hours, UTC)."""

DEGREES_PER_HOUR = 15.0
"""Longitude degrees per hour of solar time."""

HOUR_CODE_COLUMNS = ("itn", "itx", "iun", "iux", "ivx", "irrx")
"""Daily columns that hold the time of day of an extreme (decimal hours)."""

EARTH_RADIUS_KM = 6371.0
"""Mean Earth radius for great-circle distances."""

HOURLY_ANOMALY_LAGS = (0, 1, 3, 6, 12, 24, 48, 72, 120, 168)
"""Lags (hours) of the deseasonalised hourly correlations."""

DAILY_ANOMALY_LAGS = (0, 1, 2, 3, 5, 7, 14)
"""Lags (days) of the deseasonalised daily correlations."""

REGIME_START = pd.Timestamp("2018-07-01")
"""First day of the post-2018 measurement regime (D-years)."""

MAIN_METRIC_MIN_YEAR = 2019
"""First year of the main ranking metric (clean days, D-years)."""

MIN_YEARS_FOR_SLOPE = 4
"""Years a station needs for a residual trend slope."""

HOURLY_AGGREGATED = ("t", "u", "vt", "rg", "i5")
"""Hourly inputs summarised by mean, min, max for the 'hourly-derived' feature set."""

MI_SAMPLE = 40_000
"""Rows sampled to estimate mutual information."""

LGB_PARAMS = {
    "objective": "l1",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}
"""LightGBM settings of the quick CV models (same as the baseline)."""

LGB_ROUNDS = 3000
"""Maximum boosting rounds of the quick CV models."""

LGB_EARLY_STOP = 100
"""Early-stopping patience of the quick CV models (on the validation fold, DEC-025)."""

LASSO_ALPHA = 0.01
"""L1 penalty of the linear screen (standardised inputs)."""


# --------------------------------------------------------------------------------------------
# Part A — structure (steps 1–3)
# --------------------------------------------------------------------------------------------


def variable_summary(frame: pd.DataFrame, exclude: Sequence[str] = ()) -> pd.DataFrame:
    """Count, missing share and distribution of every numeric column.

    Args:
        frame: Daily or hourly frame.
        exclude: Columns to skip.

    Returns:
        One row per variable: count, missing %, mean, std, min, 1 %, median, 99 %, max.
    """
    numeric = frame.drop(columns=list(exclude)).select_dtypes("number")
    quantiles = numeric.quantile(list(QUANTILES)).T
    quantiles.columns = [f"q{int(q * 100):02d}" for q in QUANTILES]
    return pd.DataFrame(
        {
            "count": numeric.count(),
            "missing_pct": 100 * numeric.isna().mean(),
            "mean": numeric.mean(),
            "std": numeric.std(),
            "min": numeric.min(),
            **quantiles.to_dict("series"),
            "max": numeric.max(),
        }
    )


def station_coverage(bundle: DataBundle) -> pd.DataFrame:
    """Date span and completeness of each station.

    Args:
        bundle: Training bundle.

    Returns:
        One row per station: first and last day, days present, years present, days expected in
        those years, completeness %, hourly rows and hourly completeness %.
    """
    daily = bundle.daily
    years = daily[DATE_COLUMN].dt.year
    per_station = daily.assign(year=years).groupby(STATION_COLUMN)
    expected = per_station[YEAR_COLUMN].agg(
        lambda y: int(
            sum(
                366 if pd.Timestamp(year=v, month=1, day=1).is_leap_year else 365
                for v in y.unique()
            )
        )  # fmt: skip
    )
    table = pd.DataFrame(
        {
            "first_day": per_station[DATE_COLUMN].min(),
            "last_day": per_station[DATE_COLUMN].max(),
            "n_days": per_station.size(),
            "n_years": per_station[YEAR_COLUMN].nunique(),
            "expected_days": expected,
        }
    )
    table["completeness_pct"] = 100 * table["n_days"] / table["expected_days"]
    hourly_rows = bundle.hourly.groupby(STATION_COLUMN).size()
    table["hourly_rows"] = hourly_rows
    table["hourly_completeness_pct"] = 100 * hourly_rows / (FULL_DAY_HOURS * table["n_days"])
    return table


def duplicate_counts(bundle: DataBundle) -> dict[str, int]:
    """Duplicated keys in the daily and hourly frames.

    Args:
        bundle: Training bundle.

    Returns:
        ``{"daily": n, "hourly": n}``.
    """
    return {
        "daily": int(bundle.daily.duplicated([STATION_COLUMN, DATE_COLUMN]).sum()),
        "hourly": int(bundle.hourly.duplicated([STATION_COLUMN, DATE_COLUMN, HOUR_COLUMN]).sum()),
    }


def held_out_overview(raw_dir: str | Path) -> pd.DataFrame:
    """Rows per year in the test folder (keys only: no variable is read, DEC-030).

    Args:
        raw_dir: Raw data folder (contains ``test/``); relative paths start at the repo root.

    Returns:
        One row per year: number of stations and of station-days.
    """
    folder = resolve_repo_path(raw_dir) / TEST_SUBDIR
    frames = [
        pd.read_csv(path, usecols=[STATION_COLUMN, RAW_DATE_COLUMN], dtype={STATION_COLUMN: str})
        for path in sorted((folder / DAILY_SUBDIR).glob("*.csv"))
    ]
    keys = pd.concat(frames, ignore_index=True)
    keys[YEAR_COLUMN] = keys[RAW_DATE_COLUMN].str[:4].astype(int)
    overview = keys.groupby(YEAR_COLUMN).agg(
        n_stations=(STATION_COLUMN, "nunique"), n_station_days=(STATION_COLUMN, "size")
    )
    overview.attrs["n_stations_listed"] = len(pd.read_csv(folder / STATIONS_FILE))
    return overview


def missing_by(frame: pd.DataFrame, by: str, columns: Sequence[str]) -> pd.DataFrame:
    """Share of missing values per group (station or year) and column.

    Args:
        frame: Daily or hourly frame.
        by: ``"station_id"`` or ``"year"``.
        columns: Columns to inspect.

    Returns:
        Missing % (rows = groups, columns = variables).
    """
    data = frame[list(columns)].isna()
    key = frame[DATE_COLUMN].dt.year if by == YEAR_COLUMN else frame[by]
    return 100 * data.groupby(key.to_numpy()).mean()


def missing_runs(
    daily: pd.DataFrame, column: str, skip_years: Collection[int] = ()
) -> pd.DataFrame:
    """Runs of consecutive missing days of a variable (whole periods vs scattered gaps).

    Days absent from the frame count as missing too, except the days of ``skip_years`` (the
    held-out test years are absent by construction, not gaps); those days break a run.

    Args:
        daily: Daily frame.
        column: Variable to inspect.
        skip_years: Years whose days are never counted as missing.

    Returns:
        One row per run: station, first missing day, length in days.
    """
    runs = []
    for station, rows in daily.groupby(STATION_COLUMN):
        series = rows.set_index(DATE_COLUMN)[column]
        full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
        missing = full.isna().to_numpy() & ~full.index.year.isin(list(skip_years))
        if not missing.any():
            continue
        change = np.r_[True, missing[1:] != missing[:-1]]
        run_id = np.cumsum(change)
        frame = pd.DataFrame({"run": run_id, "missing": missing, "day": full.index})
        for _, run in frame[frame["missing"]].groupby("run"):
            runs.append((station, run["day"].iloc[0], len(run)))
    return pd.DataFrame(runs, columns=[STATION_COLUMN, "start", "length_days"])


def hourly_completeness(
    bundle: DataBundle, columns: Sequence[str], min_hours: int = MIN_VALID_HOURS
) -> pd.DataFrame:
    """Share of station-days by number of valid hourly values, per hourly variable.

    Station-days of the daily frame without any hourly row count as 0 valid hours.

    Args:
        bundle: Training bundle.
        columns: Hourly variables.
        min_hours: Valid hours a day needs for hourly-derived features (D-coverage).

    Returns:
        One row per variable: % of days with 24 valid hours, with ``min_hours``–23, and below
        ``min_hours``.
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    counts = bundle.hourly.groupby(keys)[list(columns)].count()
    counts = counts.reindex(pd.MultiIndex.from_frame(bundle.daily[keys]), fill_value=0)
    return pd.DataFrame(
        {
            "pct_24": 100 * (counts == FULL_DAY_HOURS).mean(),
            f"pct_{min_hours}_23": 100 * ((counts >= min_hours) & (counts < FULL_DAY_HOURS)).mean(),
            f"pct_below_{min_hours}": 100 * (counts < min_hours).mean(),
        }
    )


def missing_target_with_hours(
    bundle: DataBundle, min_hours: int = MIN_VALID_HOURS
) -> dict[str, int]:
    """Days whose ``dh`` is missing although the hourly ``h`` is (almost) complete.

    Args:
        bundle: Training bundle.
        min_hours: Valid hourly ``h`` values that make a day (almost) complete.

    Returns:
        ``{"dh_missing": n, "with_enough_hourly_h": n}``.
    """
    consistency = hourly_vs_daily(bundle)
    missing = consistency[DAILY_TARGET].isna()
    enough = consistency["h_hours"].fillna(0) >= min_hours
    return {"dh_missing": int(missing.sum()), "with_enough_hourly_h": int((missing & enough).sum())}


def range_violations(
    frame: pd.DataFrame, ranges: Mapping[str, tuple[float, float]]
) -> pd.DataFrame:
    """Values outside physically plausible ranges.

    Args:
        frame: Daily or hourly frame.
        ranges: Variable → (low, high), inclusive.

    Returns:
        One row per variable: range, counts below / above, share of known values.
    """
    rows = []
    for column, (low, high) in ranges.items():
        if column not in frame:
            continue
        values = frame[column]
        below, above = int((values < low).sum()), int((values > high).sum())
        rows.append(
            {
                "variable": column,
                "low": low,
                "high": high,
                "n_below": below,
                "n_above": above,
                "pct_outside": 100 * (below + above) / max(values.count(), 1),
            }
        )
    return pd.DataFrame(rows).set_index("variable")


def outside_range_rows(
    frame: pd.DataFrame, ranges: Mapping[str, tuple[float, float]], keys: Sequence[str]
) -> pd.DataFrame:
    """Rows with a value outside its plausible range, one row per offending value.

    Args:
        frame: Daily or hourly frame.
        ranges: Variable → (low, high), inclusive.
        keys: Identifying columns to keep (station, date, hour…).

    Returns:
        Long table: the ``keys``, ``variable`` and ``value``.
    """
    parts = [pd.DataFrame(columns=[*keys, "variable", "value"])]
    for column, (low, high) in ranges.items():
        if column not in frame:
            continue
        bad = frame[(frame[column] < low) | (frame[column] > high)]
        parts.append(bad[list(keys)].assign(variable=column, value=bad[column].to_numpy()))
    return pd.concat([p for p in parts if not p.empty] or parts[:1], ignore_index=True)


def hourly_spikes(hourly: pd.DataFrame, steps: Mapping[str, float] = SPIKE_STEP) -> pd.DataFrame:
    """Hour-to-hour jumps larger than a threshold (consecutive hours of a station only).

    Args:
        hourly: Hourly frame sorted by station and time.
        steps: Variable → maximum plausible change in one hour.

    Returns:
        One row per variable: threshold, number of spikes, share of hourly steps.
    """
    consecutive = (hourly[STATION_COLUMN] == hourly[STATION_COLUMN].shift()) & (
        hourly[HOUR_START_COLUMN].diff() == pd.Timedelta(hours=1)
    )
    rows = []
    for column, step in steps.items():
        jump = hourly[column].diff().abs().where(consecutive)
        rows.append(
            {
                "variable": column,
                "max_step": step,
                "n_spikes": int((jump > step).sum()),
                "pct_steps": 100 * (jump > step).sum() / max(jump.count(), 1),
            }
        )
    return pd.DataFrame(rows).set_index("variable")


# --------------------------------------------------------------------------------------------
# Part B — target (steps 4–6)
# --------------------------------------------------------------------------------------------


def target_summary(daily: pd.DataFrame, by: pd.Series | None = None) -> pd.DataFrame:
    """Distribution of ``dh``: mass at 0 and 24 h, mean, quartiles.

    Args:
        daily: Daily frame.
        by: Optional grouping aligned with ``daily`` (climate group, month…).

    Returns:
        One row per group (or one row ``all``).
    """
    target = daily[DAILY_TARGET]
    keys = by if by is not None else pd.Series("all", index=daily.index)
    grouped = target.groupby(keys.to_numpy())
    return pd.DataFrame(
        {
            "n_days": grouped.count(),
            "mean": grouped.mean(),
            "median": grouped.median(),
            "q25": grouped.quantile(0.25),
            "q75": grouped.quantile(0.75),
            "pct_zero": grouped.apply(lambda s: 100 * (s.dropna() == 0).mean()),
            "pct_24": grouped.apply(lambda s: 100 * (s.dropna() >= FULL_DAY_HOURS).mean()),
        }
    )


def hourly_vs_daily(bundle: DataBundle) -> pd.DataFrame:
    """Compare ``dh`` with the sum of the hourly wetness ``h`` of the same day.

    Args:
        bundle: Training bundle.

    Returns:
        One row per station-day: ``dh``, ``h_sum``, ``h_hours`` (known hours), ``h_max``,
        ``diff`` = ``h_sum − dh``.
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    hourly = bundle.hourly.groupby(keys)[HOURLY_TARGET].agg(
        h_sum="sum", h_hours="count", h_max="max"
    )
    merged = bundle.daily[[*keys, DAILY_TARGET]].merge(hourly.reset_index(), on=keys, how="left")
    merged["diff"] = merged["h_sum"] - merged[DAILY_TARGET]
    return merged


def day_alignment(
    bundle: DataBundle,
    hourly_column: str,
    daily_column: str,
    shifts: Sequence[int] = tuple(range(-12, 13)),
) -> pd.DataFrame:
    """Which 24-hour window of hourly values best reproduces a daily value.

    For a shift ``s`` the hourly rows whose interval starts in ``[D + s h, D + 24 h + s h)`` are
    summed and compared with the daily value of day ``D`` (complete windows only).

    Args:
        bundle: Training bundle.
        hourly_column: Hourly variable (e.g. ``"h"`` or ``"rr"``).
        daily_column: Daily variable (e.g. ``"dh"`` or ``"rr"``).
        shifts: Window shifts in hours.

    Returns:
        One row per shift: MAE, correlation and number of compared days.
    """
    hourly = bundle.hourly[[STATION_COLUMN, HOUR_START_COLUMN, hourly_column]]
    daily = bundle.daily[[STATION_COLUMN, DATE_COLUMN, daily_column]].rename(
        columns={daily_column: "daily"}
    )
    rows = []
    for shift in shifts:
        day = (hourly[HOUR_START_COLUMN] - pd.Timedelta(hours=shift)).dt.floor("D")
        sums = hourly.groupby([hourly[STATION_COLUMN], day])[hourly_column].agg(["sum", "count"])
        sums = sums[sums["count"] == FULL_DAY_HOURS].reset_index()
        sums.columns = [STATION_COLUMN, DATE_COLUMN, "hourly_sum", "count"]
        merged = daily.merge(sums, on=[STATION_COLUMN, DATE_COLUMN]).dropna()
        rows.append(
            {
                "shift_h": shift,
                "mae": (merged["hourly_sum"] - merged["daily"]).abs().mean(),
                "corr": merged["hourly_sum"].corr(merged["daily"]),
                "n_days": len(merged),
            }
        )
    return pd.DataFrame(rows).set_index("shift_h")


def window_alignment(
    daily: pd.DataFrame,
    hourly: pd.DataFrame,
    pairs: Mapping[str, tuple[str, str]],
    shifts: Sequence[int] = WINDOW_SHIFTS,
) -> pd.DataFrame:
    """Which 24-hour window each daily variable summarises (generalises :func:`day_alignment`).

    For a shift ``s`` day ``D`` covers the hourly intervals starting in
    ``[D + s h, D + 24 h + s h)``; the hourly statistic over that window is compared with the daily
    value (windows with 24 valid hourly values only).

    Args:
        daily: Daily frame.
        hourly: Hourly frame (may hold derived columns, e.g. ``u8 + u9``).
        pairs: Daily variable → (hourly variable, statistic: ``"sum"``, ``"mean"``, ``"min"`` or
            ``"max"``).
        shifts: Window shifts in hours.

    Returns:
        Daily variables × shifts (MAE between the daily value and the hourly statistic), plus
        ``best_shift``.
    """
    hourly_columns = sorted({column for column, _ in pairs.values()})
    reference = daily.set_index([STATION_COLUMN, DATE_COLUMN])
    table: dict[str, dict[int, float]] = {}
    for shift in shifts:
        day = (hourly[HOUR_START_COLUMN] - pd.Timedelta(hours=shift)).dt.floor("D")
        grouped = hourly.groupby([hourly[STATION_COLUMN], day.rename(DATE_COLUMN)])
        counts = grouped[hourly_columns].count()
        for daily_column, (hourly_column, statistic) in pairs.items():
            values = grouped[hourly_column].agg(statistic)
            values = values.where(counts[hourly_column] == FULL_DAY_HOURS).rename("hourly")
            joined = pd.concat([values, reference[daily_column].rename("daily")], axis=1)
            joined = joined.dropna()
            table.setdefault(daily_column, {})[shift] = float(
                (joined["hourly"] - joined["daily"]).abs().mean()
            )
    result = pd.DataFrame(table).T
    result["best_shift"] = result[list(shifts)].idxmin(axis=1)
    return result


def radiation_timing(
    bundle: DataBundle, month: int = RADIATION_MONTH, threshold: float = SUNRISE_RG
) -> pd.DataFrame:
    """Daily radiation cycle per station, to check the clock of the hourly files.

    If the clock is UTC, the radiation peaks in the hour ending just after solar noon,
    ``12 − longitude / 15`` UTC; at local time it peaks near ``heure`` 12–13 everywhere.

    Args:
        bundle: Training bundle.
        month: Month averaged (long days).
        threshold: Mean hourly ``rg`` above which an hour counts as daylight (J/cm²).

    Returns:
        One row per station: ``heure`` of the highest mean ``rg``, first daylight ``heure``,
        longitude and the solar noon in UTC hours.
    """
    rows = bundle.hourly[bundle.hourly[DATE_COLUMN].dt.month == month]
    profile = rows.groupby([STATION_COLUMN, HOUR_COLUMN])["rg"].mean().unstack()
    longitude = bundle.stations.set_index(STATION_COLUMN)["longitude"].reindex(profile.index)
    return pd.DataFrame(
        {
            "peak_heure": profile.idxmax(axis=1),
            "first_daylight_heure": (profile > threshold).idxmax(axis=1),
            "longitude": longitude,
            "solar_noon_utc": SOLAR_NOON_UTC - longitude / DEGREES_PER_HOUR,
        }
    )


def hour_code_summary(
    daily: pd.DataFrame, columns: Sequence[str] = HOUR_CODE_COLUMNS
) -> pd.DataFrame:
    """Format of the time-of-day columns (decimal hours or codes?).

    Args:
        daily: Daily frame.
        columns: Time-of-day columns.

    Returns:
        One row per column: count, min, max, % of zeros, % of non-integer values and % of values
        on a 0.1 h grid.
    """
    rows = {}
    for column in columns:
        values = daily[column].dropna()
        tenths = values * 10
        rows[column] = {
            "count": len(values),
            "min": values.min(),
            "max": values.max(),
            "pct_zero": 100 * (values == 0).mean(),
            "pct_non_integer": 100 * (values % 1 != 0).mean(),
            "pct_on_tenths": 100 * np.isclose(tenths, tenths.round()).mean(),
        }
    return pd.DataFrame(rows).T


def no_rain_code(daily: pd.DataFrame) -> pd.Series:
    """Share of ``irrx`` = 0 by class of daily rain (is 0 a 'no rain' code?).

    Args:
        daily: Daily frame.

    Returns:
        Share of days with ``irrx`` = 0 for ``rr`` = 0, 0 < ``rr`` < 1 and ``rr`` ≥ 1 mm.
    """
    rain = daily["rr"]
    classes = {"rr = 0": rain == 0, "0 < rr < 1": (rain > 0) & (rain < 1), "rr >= 1": rain >= 1}
    return pd.Series(
        {name: float((daily.loc[mask, "irrx"] == 0).mean()) for name, mask in classes.items()}
    )


def civil_day_rain(hourly: pd.DataFrame) -> pd.Series:
    """Rain of the civil day: sum of the hourly ``rr`` of each station-day.

    Args:
        hourly: Hourly frame.

    Returns:
        Rain (mm) indexed by station and date; NaN when no hourly value is known.
    """
    return hourly.groupby([STATION_COLUMN, DATE_COLUMN])["rr"].sum(min_count=1)


def _constant_runs(series: pd.Series, min_days: int) -> pd.Series:
    """Flag days inside runs of at least ``min_days`` identical consecutive values.

    Args:
        series: Values of one station ordered by date.
        min_days: Minimum run length.

    Returns:
        Boolean series aligned with ``series``.
    """
    change = series.ne(series.shift())
    run_id = change.cumsum()
    lengths = series.groupby(run_id).transform("size")
    return (lengths >= min_days) & series.notna()


def sensor_flags(bundle: DataBundle) -> pd.DataFrame:
    """Sensor-failure days (D-clean-sensor).

    Flags: ``constant_run`` (≥ 7 identical consecutive non-zero ``dh``), ``long_zero_run``
    (≥ 30 consecutive days at 0 h), ``wet_dry_day`` (``dh`` ≥ 12 h on a day without rain whose
    minimum humidity is below 40 %), ``dry_rainy_day`` (``dh`` = 0 with ≥ 5 mm of civil-day
    hourly rain), ``sum_mismatch`` (|Σh − dh| > 2 h on a complete hourly day) and
    ``h_out_of_range`` (an hourly ``h`` outside [0, 1]). ``any_flag`` combines
    :data:`USED_FLAGS`; ``wet_dry_day`` is shown but not used.

    Args:
        bundle: Training bundle.

    Returns:
        One row per station-day with the flags and ``any_flag``.
    """
    daily = bundle.daily.sort_values([STATION_COLUMN, DATE_COLUMN])
    target = daily[DAILY_TARGET]
    flags = daily[[STATION_COLUMN, DATE_COLUMN, DAILY_TARGET]].copy()
    by_station = target.groupby(daily[STATION_COLUMN])
    flags["constant_run"] = by_station.transform(lambda s: _constant_runs(s, CONSTANT_RUN_DAYS)) & (
        target != 0
    )
    flags["long_zero_run"] = by_station.transform(lambda s: _constant_runs(s, ZERO_RUN_DAYS)) & (
        target == 0
    )
    flags["wet_dry_day"] = (
        (target >= DRY_DAY_MIN_DH) & (daily["rr"] == 0) & (daily["un"] < DRY_DAY_MAX_UN)
    )
    index = pd.MultiIndex.from_frame(flags[[STATION_COLUMN, DATE_COLUMN]])
    rain = civil_day_rain(bundle.hourly).reindex(index).to_numpy()
    flags["dry_rainy_day"] = (target == 0).to_numpy() & (rain >= RAINY_DAY_MIN_RR)
    consistency = hourly_vs_daily(bundle).set_index([STATION_COLUMN, DATE_COLUMN])
    consistency = consistency.reindex(index)
    complete = consistency["h_hours"].to_numpy() == FULL_DAY_HOURS
    flags["sum_mismatch"] = complete & (consistency["diff"].abs().to_numpy() > SUM_MISMATCH_HOURS)
    flags["h_out_of_range"] = (consistency["h_max"].to_numpy() > 1) | (
        consistency["h_max"].to_numpy() < 0
    )
    flags["any_flag"] = flags[list(USED_FLAGS)].any(axis=1)
    return flags


def zero_run_sensitivity(
    daily: pd.DataFrame, lengths: Sequence[int] = ZERO_RUN_CANDIDATES
) -> pd.DataFrame:
    """How many days each zero-run threshold would remove, and how humid those days are.

    Args:
        daily: Daily frame.
        lengths: Minimum lengths (days) of a run of ``dh`` = 0.

    Returns:
        One row per length: % of all days inside such runs, mean ``u9`` of those days and of the
        other ``dh`` = 0 days, % of the run days in June–August.
    """
    daily = daily.sort_values([STATION_COLUMN, DATE_COLUMN])
    target = daily[DAILY_TARGET]
    zero = target == 0
    by_station = target.groupby(daily[STATION_COLUMN])
    rows = {}
    for length in lengths:
        in_run = by_station.transform(lambda s, n=length: _constant_runs(s, n)) & zero
        rows[length] = {
            "pct_days": 100 * in_run.mean(),
            "u9_mean_in_runs": daily.loc[in_run, "u9"].mean(),
            "u9_mean_other_zero_days": daily.loc[zero & ~in_run, "u9"].mean(),
            "pct_in_jun_aug": 100
            * daily.loc[in_run, DATE_COLUMN].dt.month.isin(SUMMER_MONTHS).mean(),
        }
    table = pd.DataFrame(rows).T
    table.index.name = "min_run_days"
    return table


def yearly_means(daily: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean of a daily variable per station and year (drift and level shifts).

    Args:
        daily: Daily frame.
        column: Variable.

    Returns:
        Stations × years table.
    """
    year = daily[DATE_COLUMN].dt.year.rename(YEAR_COLUMN)
    return daily.groupby([daily[STATION_COLUMN], year])[column].mean().unstack(YEAR_COLUMN)


def yearly_anomalies(daily: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Network mean, per year, of each station's yearly mean minus its overall mean.

    Args:
        daily: Daily frame (e.g. clean days only).
        columns: Daily variables.

    Returns:
        Years × variables.
    """
    year = daily[DATE_COLUMN].dt.year.rename(YEAR_COLUMN)
    means = daily.groupby([daily[STATION_COLUMN], year])[list(columns)].mean()
    anomaly = means - means.groupby(level=STATION_COLUMN).transform("mean")
    return anomaly.groupby(level=YEAR_COLUMN).mean()


def ols_residual(daily: pd.DataFrame, predictors: Sequence[str]) -> pd.Series:
    """Residual of a pooled linear fit ``dh ~ predictors`` (the weather explains part of ``dh``).

    Args:
        daily: Daily frame.
        predictors: Daily inputs of the fit.

    Returns:
        ``dh`` − fit, aligned with ``daily`` (NaN where an input or ``dh`` is missing);
        ``attrs["coefficients"]`` holds the fit.
    """
    data = daily[[*predictors, DAILY_TARGET]].dropna()
    design = np.c_[np.ones(len(data)), data[list(predictors)].to_numpy()]
    coefficients, *_ = np.linalg.lstsq(design, data[DAILY_TARGET].to_numpy(), rcond=None)
    residual = pd.Series(np.nan, index=daily.index, name="residual")
    residual.loc[data.index] = data[DAILY_TARGET].to_numpy() - design @ coefficients
    residual.attrs["coefficients"] = dict(
        zip(["intercept", *predictors], coefficients.round(4).tolist(), strict=True)
    )
    return residual


def period_anomaly(daily: pd.DataFrame, values: pd.Series, freq: str) -> pd.Series:
    """Network mean, per period, of each station's period mean of ``values`` minus its mean.

    Args:
        daily: Daily frame giving the station and date of each value.
        values: Values aligned with ``daily`` (e.g. a residual).
        freq: Pandas period frequency (``"Y"`` for years, ``"Q"`` for quarters).

    Returns:
        Mean anomaly per period.
    """
    period = daily[DATE_COLUMN].dt.to_period(freq).rename("period")
    means = values.groupby([daily[STATION_COLUMN], period]).mean()
    anomaly = means - means.groupby(level=STATION_COLUMN).transform("mean")
    return anomaly.groupby(level="period").mean()


def regime_shift_by_station(
    daily: pd.DataFrame, values: pd.Series, start: pd.Timestamp = REGIME_START
) -> pd.Series:
    """Per station: mean of ``values`` from ``start`` on minus the mean before.

    Args:
        daily: Daily frame giving the station and date of each value.
        values: Values aligned with ``daily`` (e.g. a residual).
        start: First day of the new regime.

    Returns:
        Shift (after − before) of each station with data on both sides.
    """
    after = (daily[DATE_COLUMN] >= start).rename("after")
    means = values.groupby([daily[STATION_COLUMN], after]).mean().unstack("after")
    if True not in means or False not in means:
        return pd.Series(dtype=float, name="shift")
    return (means[True] - means[False]).dropna().rename("shift")


def hourly_target_resolution(hourly: pd.DataFrame) -> pd.DataFrame:
    """Resolution of the hourly wetness per year (did the sensor or its processing change?).

    Args:
        hourly: Hourly frame.

    Returns:
        One row per year: % of fractional ``h`` (0 < h < 1), number of distinct fractional
        values and % of hours with ``h`` = 1.
    """
    data = hourly[[DATE_COLUMN, HOURLY_TARGET]].dropna()
    year = data[DATE_COLUMN].dt.year.rename(YEAR_COLUMN)
    value = data[HOURLY_TARGET]
    fractional = (value > 0) & (value < 1)
    return pd.DataFrame(
        {
            "pct_fractional": 100 * fractional.groupby(year).mean(),
            "n_distinct_fractions": value[fractional].round(4).groupby(year[fractional]).nunique(),
            "pct_h_equal_1": 100 * (value == 1).groupby(year).mean(),
        }
    )


# --------------------------------------------------------------------------------------------
# Part C — space (steps 7–8)
# --------------------------------------------------------------------------------------------


def station_table(bundle: DataBundle, groups: Mapping[str, str]) -> pd.DataFrame:
    """One row per station: coordinates, climate group and target summary.

    Args:
        bundle: Training bundle.
        groups: Station → climate group.

    Returns:
        Stations with latitude, longitude, altitude, climate, days, mean / median ``dh``,
        % of 0 h and of 24 h days.
    """
    stations = bundle.stations.set_index(STATION_COLUMN)
    target = bundle.daily.groupby(STATION_COLUMN)[DAILY_TARGET]
    table = stations[["name", "latitude", "longitude", "altitude"]].copy()
    table[GROUP_COLUMN] = table.index.map(groups)
    table["n_days"] = target.count()
    table["dh_mean"] = target.mean()
    table["dh_median"] = target.median()
    table["pct_zero"] = target.apply(lambda s: 100 * (s.dropna() == 0).mean())
    table["pct_24"] = target.apply(lambda s: 100 * (s.dropna() >= FULL_DAY_HOURS).mean())
    return table


def station_bias(daily: pd.DataFrame, predictor: str = "u9") -> pd.DataFrame:
    """Per-station mean residual of a one-variable linear baseline ``dh ≈ a + b · predictor``.

    A large residual means the station is wetter or drier than its humidity suggests (sensor,
    exposure or microclimate), which spatial descriptors would have to explain.

    Args:
        daily: Daily frame.
        predictor: Daily variable of the baseline.

    Returns:
        One row per station: mean residual and its standard deviation; ``attrs`` holds the fit.
    """
    data = daily[[STATION_COLUMN, predictor, DAILY_TARGET]].dropna()
    slope, intercept = np.polyfit(data[predictor], data[DAILY_TARGET], 1)
    residual = data[DAILY_TARGET] - (intercept + slope * data[predictor])
    table = residual.groupby(data[STATION_COLUMN]).agg(["mean", "std"])
    table.columns = ["mean_residual", "std_residual"]
    table.attrs["fit"] = {"intercept": intercept, "slope": slope, "predictor": predictor}
    return table


def explained_by_means(
    values: pd.Series, groupings: Mapping[str, Sequence[pd.Series]]
) -> pd.Series:
    """Share of the variance of ``values`` explained by the means of each grouping.

    Args:
        values: Values (target or residual).
        groupings: Name → key series aligned with ``values`` (e.g. ``[station]`` or
            ``[station, year]``).

    Returns:
        Explained share (0–1) per grouping.
    """
    known = values.notna()
    total = values[known].var()
    shares = {}
    for name, keys in groupings.items():
        means = values[known].groupby([key[known] for key in keys]).transform("mean")
        shares[name] = float(means.var() / total)
    return pd.Series(shares)


def linear_fit_by_group(daily: pd.DataFrame, x: str, y: str, group: pd.Series) -> pd.DataFrame:
    """Least-squares line ``y = intercept + slope · x`` inside each group.

    Args:
        daily: Daily frame.
        x: Predictor column.
        y: Response column.
        group: Group of each row (aligned with ``daily``).

    Returns:
        One row per group: intercept, slope and number of rows.
    """
    data = pd.DataFrame({"x": daily[x], "y": daily[y], "group": group}).dropna()
    rows = {}
    for name, part in data.groupby("group"):
        slope, intercept = np.polyfit(part["x"], part["y"], 1)
        rows[name] = {"intercept": intercept, "slope": slope, "n": len(part)}
    return pd.DataFrame(rows).T


def _distance_km(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Great-circle distances between all pairs of points.

    Args:
        latitude: Latitudes in degrees.
        longitude: Longitudes in degrees.

    Returns:
        Square matrix of distances in km.
    """
    lat, lon = np.radians(latitude), np.radians(longitude)
    cosine = np.sin(lat[:, None]) * np.sin(lat) + np.cos(lat[:, None]) * np.cos(lat) * np.cos(
        lon[:, None] - lon
    )
    return EARTH_RADIUS_KM * np.arccos(np.clip(cosine, -1, 1))


def bias_spatial_correlation(bias: pd.Series, stations: pd.DataFrame) -> dict[str, float]:
    """Is a station's bias predictable from the other stations' biases (spatial structure)?

    Args:
        bias: Mean residual per station (index = station).
        stations: Station frame with latitude and longitude.

    Returns:
        Number of stations, median nearest-neighbour distance (km) and the Spearman correlation of
        each bias with the nearest neighbour's and with the inverse-squared-distance average of
        all the others.
    """
    coords = stations.set_index(STATION_COLUMN).loc[bias.index]
    distance = _distance_km(coords["latitude"].to_numpy(), coords["longitude"].to_numpy())
    np.fill_diagonal(distance, np.inf)
    values = bias.to_numpy()
    nearest = distance.argmin(axis=1)
    weights = 1 / distance**2
    weighted = weights @ values / weights.sum(axis=1)
    return {
        "n_stations": len(values),
        "median_nearest_km": float(np.median(distance.min(axis=1))),
        "spearman_nearest": float(spearmanr(values, values[nearest]).statistic),
        "spearman_idw": float(spearmanr(values, weighted).statistic),
    }


# --------------------------------------------------------------------------------------------
# Part D — time (steps 9–13)
# --------------------------------------------------------------------------------------------


def monthly_climatology(daily: pd.DataFrame, groups: Mapping[str, str]) -> pd.DataFrame:
    """Mean ``dh`` per climate group and calendar month (stations weighted equally).

    Args:
        daily: Daily frame.
        groups: Station → climate group.

    Returns:
        Months × climate groups.
    """
    month = daily[DATE_COLUMN].dt.month.rename(MONTH_COLUMN)
    per_station = daily.groupby([daily[STATION_COLUMN], month])[DAILY_TARGET].mean().reset_index()
    per_station[GROUP_COLUMN] = per_station[STATION_COLUMN].map(groups)
    return per_station.groupby([MONTH_COLUMN, GROUP_COLUMN])[DAILY_TARGET].mean().unstack()


def stl_monthly(daily: pd.DataFrame, station: str) -> pd.DataFrame:
    """STL decomposition (period 12) of a station's monthly mean ``dh``.

    Missing months are interpolated linearly (gaps across missing years are bridged, which is
    acceptable for a visual decomposition only).

    Args:
        daily: Daily frame.
        station: Station identifier.

    Returns:
        Monthly ``observed``, ``trend``, ``seasonal`` and ``resid``.
    """
    rows = daily[daily[STATION_COLUMN] == station].set_index(DATE_COLUMN)[DAILY_TARGET]
    monthly = rows.resample("MS").mean().interpolate(limit_direction="both")
    result = STL(monthly, period=12, robust=True).fit()
    return pd.DataFrame(
        {
            "observed": monthly,
            "trend": result.trend,
            "seasonal": result.seasonal,
            "resid": result.resid,
        }
    )


def diurnal_profile(hourly: pd.DataFrame, groups: Mapping[str, str]) -> pd.DataFrame:
    """Mean hourly wetness by hour of day, season and climate group (h clipped to [0, 1]).

    Args:
        hourly: Hourly frame.
        groups: Station → climate group.

    Returns:
        Long table: season, climate, ``heure`` and mean ``h``.
    """
    h = hourly[HOURLY_TARGET].clip(0, 1)
    season = hourly[DATE_COLUMN].dt.month.map(SEASONS).rename("season")
    group = hourly[STATION_COLUMN].map(groups).rename(GROUP_COLUMN)
    return h.groupby([season, group, hourly[HOUR_COLUMN]]).mean().rename("h_mean").reset_index()


def wet_spells(hourly: pd.DataFrame, threshold: float = WET_HOUR_THRESHOLD) -> pd.DataFrame:
    """Contiguous wet spells (``h`` ≥ threshold) and whether they cross midnight.

    Args:
        hourly: Hourly frame sorted by station and time.
        threshold: Wetness fraction from which an hour is wet.

    Returns:
        One row per spell: station, start, length in hours, ``crosses_midnight``.
    """
    wet = (hourly[HOURLY_TARGET] >= threshold).to_numpy()
    station = hourly[STATION_COLUMN].to_numpy()
    start = hourly[HOUR_START_COLUMN]
    contiguous = (
        np.r_[False, (station[1:] == station[:-1])]
        & (start.diff() == pd.Timedelta(hours=1)).to_numpy()
    )
    new_spell = wet & ~(np.r_[False, wet[:-1]] & contiguous)
    spell_id = np.cumsum(new_spell)
    frame = pd.DataFrame(
        {"spell": spell_id[wet], "station": station[wet], "start": start[wet].to_numpy()}
    )
    frame["day"] = frame["start"].dt.floor("D")
    spells = frame.groupby("spell").agg(
        station=("station", "first"),
        start=("start", "first"),
        length_h=("start", "size"),
        n_days=("day", "nunique"),
    )
    spells["crosses_midnight"] = spells["n_days"] > 1
    return spells.drop(columns="n_days").reset_index(drop=True)


def lagged_correlation(
    hourly: pd.DataFrame, drivers: Sequence[str], max_lag: int = 72
) -> pd.DataFrame:
    """Correlation of the hourly wetness with each driver ``k`` hours earlier.

    Each station's series is put on a complete hourly grid first, so a shift never jumps over a
    gap. Includes the dew-point depression ``dpd = t − Td`` as a driver when requested.

    Args:
        hourly: Hourly frame.
        drivers: Hourly variables (and/or ``"dpd"``).
        max_lag: Largest lag in hours.

    Returns:
        Lags (0 … max_lag) × drivers, Pearson correlation pooled over stations.
    """
    columns = [HOURLY_TARGET, *[d for d in drivers if d != "dpd"], "t", "u"]
    pieces = []
    for _, rows in hourly.groupby(STATION_COLUMN):
        grid = rows.set_index(HOUR_START_COLUMN)[list(dict.fromkeys(columns))]
        grid = grid.reindex(pd.date_range(grid.index.min(), grid.index.max(), freq="h"))
        grid[HOURLY_TARGET] = grid[HOURLY_TARGET].clip(0, 1)
        grid["dpd"] = grid["t"] - dew_point(grid["t"].to_numpy(), grid["u"].to_numpy())
        lagged = {
            (driver, lag): grid[driver].shift(lag)
            for driver in drivers
            for lag in range(max_lag + 1)
        }
        pieces.append(pd.concat({**lagged, ("h", 0): grid[HOURLY_TARGET]}, axis=1))
    data = pd.concat(pieces, ignore_index=True)
    target = data[("h", 0)]
    table = {
        driver: [target.corr(data[(driver, lag)]) for lag in range(max_lag + 1)]
        for driver in drivers
    }
    return pd.DataFrame(table, index=pd.RangeIndex(max_lag + 1, name="lag_h"))


def station_acf(daily: pd.DataFrame, column: str, n_lags: int = 30) -> pd.DataFrame:
    """Mean ACF and PACF over stations of a daily series (complete daily grid per station).

    Args:
        daily: Daily frame (or OOF residuals with ``station_id``, ``date`` and ``column``).
        column: Series to analyse.
        n_lags: Largest lag in days.

    Returns:
        Lags × (``acf``, ``pacf``), averaged over stations.
    """
    acfs, pacfs = [], []
    for _, rows in daily.groupby(STATION_COLUMN):
        series = rows.set_index(DATE_COLUMN)[column]
        series = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
        if series.count() < 3 * n_lags:
            continue
        acfs.append(acf(series.to_numpy(), nlags=n_lags, missing="conservative"))
        filled = series.interpolate(limit=3).dropna().to_numpy()
        pacfs.append(pacf(filled, nlags=n_lags))
    return pd.DataFrame(
        {"acf": np.mean(acfs, axis=0), "pacf": np.mean(pacfs, axis=0)},
        index=pd.RangeIndex(n_lags + 1, name="lag_days"),
    )


def _lagged_correlation_on_grid(
    frame: pd.DataFrame,
    time_column: str,
    freq: str,
    target: str,
    drivers: Sequence[str],
    lags: Sequence[int],
) -> pd.DataFrame:
    """Correlation of ``target`` with each driver ``k`` steps earlier, pooled over stations.

    Each station is put on a complete time grid first, so a shift never jumps over a gap.

    Args:
        frame: Frame with ``station_id``, ``time_column``, ``target`` and the drivers.
        time_column: Time column.
        freq: Grid frequency (``"h"`` or ``"D"``).
        target: Response column.
        drivers: Driver columns.
        lags: Lags in grid steps.

    Returns:
        Lags × drivers.
    """
    columns = [target, *drivers]
    grids = []
    for station, rows in frame.groupby(STATION_COLUMN):
        grid = rows.set_index(time_column)[columns]
        grid = grid.reindex(pd.date_range(grid.index.min(), grid.index.max(), freq=freq))
        grids.append(grid.assign(**{STATION_COLUMN: station}))
    data = pd.concat(grids, ignore_index=True)
    by_station = data.groupby(STATION_COLUMN, sort=False)
    table = {}
    for lag in lags:
        shifted = by_station[list(drivers)].shift(lag)
        table[lag] = {driver: data[target].corr(shifted[driver]) for driver in drivers}
    result = pd.DataFrame(table).T
    result.index.name = "lag"
    return result


def hourly_anomaly_correlation(
    hourly: pd.DataFrame,
    drivers: Sequence[str] = ("u", "dpd", "rr"),
    lags: Sequence[int] = HOURLY_ANOMALY_LAGS,
) -> pd.DataFrame:
    """Lagged correlation of hourly wetness with drivers, after removing the mean cycles.

    Every series (``h`` clipped to [0, 1], drivers, dew-point depression ``dpd``) has its station
    × month × hour mean removed, so the seasonal and diurnal cycles do not create memory.

    Args:
        hourly: Hourly frame.
        drivers: Hourly drivers (``"dpd"`` is computed from ``t`` and ``u``).
        lags: Lags in hours.

    Returns:
        Lags (hours) × drivers.
    """
    frame = hourly[[STATION_COLUMN, DATE_COLUMN, HOUR_COLUMN, HOUR_START_COLUMN]].copy()
    frame[HOURLY_TARGET] = hourly[HOURLY_TARGET].clip(0, 1)
    for driver in drivers:
        if driver == "dpd":
            t, u = hourly["t"].to_numpy(), hourly["u"].to_numpy()
            frame["dpd"] = t - dew_point(t, u)
        else:
            frame[driver] = hourly[driver]
    columns = [HOURLY_TARGET, *drivers]
    keys = [frame[STATION_COLUMN], frame[DATE_COLUMN].dt.month, frame[HOUR_COLUMN]]
    frame[columns] = frame[columns] - frame.groupby(keys)[columns].transform("mean")
    return _lagged_correlation_on_grid(frame, HOUR_START_COLUMN, "h", HOURLY_TARGET, drivers, lags)


def daily_anomaly_correlation(
    daily: pd.DataFrame,
    drivers: Sequence[str] = ("u9", "um", "rr"),
    lags: Sequence[int] = DAILY_ANOMALY_LAGS,
) -> pd.DataFrame:
    """Lagged correlation of ``dh`` with daily drivers, after removing station × month means.

    Args:
        daily: Daily frame.
        drivers: Daily drivers.
        lags: Lags in days.

    Returns:
        Lags (days) × drivers.
    """
    columns = [DAILY_TARGET, *drivers]
    frame = daily[[STATION_COLUMN, DATE_COLUMN, *columns]].copy()
    keys = [frame[STATION_COLUMN], frame[DATE_COLUMN].dt.month]
    frame[columns] = frame[columns] - frame.groupby(keys)[columns].transform("mean")
    return _lagged_correlation_on_grid(frame, DATE_COLUMN, "D", DAILY_TARGET, drivers, lags)


# --------------------------------------------------------------------------------------------
# Part E — relationships and features (steps 14–16)
# --------------------------------------------------------------------------------------------


def hourly_aggregates(
    hourly: pd.DataFrame, columns: Sequence[str] = HOURLY_AGGREGATED
) -> pd.DataFrame:
    """Generic daily summaries of hourly inputs (mean, min, max) — the 'hourly-derived' set.

    Args:
        hourly: Hourly frame.
        columns: Hourly inputs to summarise.

    Returns:
        One row per station-day with ``<column>_h_<stat>`` columns.
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    present = [c for c in columns if c in hourly]
    table = hourly.groupby(keys)[present].agg(["mean", "min", "max"])
    table.columns = [f"{column}_h_{stat}" for column, stat in table.columns]
    return table.reset_index()


def spearman_with_target(features: pd.DataFrame, target: pd.Series) -> pd.Series:
    """Spearman correlation of each feature with the target.

    Args:
        features: Feature table.
        target: Target aligned with ``features``.

    Returns:
        Correlations sorted by absolute value (strongest first).
    """
    ranks = features.rank()
    correlations = ranks.corrwith(target.rank())
    return correlations.reindex(correlations.abs().sort_values(ascending=False).index)


def spearman_by_group(features: pd.DataFrame, target: pd.Series, group: pd.Series) -> pd.DataFrame:
    """Spearman correlation of each feature with the target inside each climate group.

    Args:
        features: Feature table.
        target: Target aligned with ``features``.
        group: Climate group aligned with ``features``.

    Returns:
        Features × groups.
    """
    columns = {
        name: spearman_with_target(features[group == name], target[group == name])
        for name in sorted(group.dropna().unique())
    }
    return pd.DataFrame(columns)


def mutual_information(
    features: pd.DataFrame, target: pd.Series, sample: int = MI_SAMPLE, seed: int = 0
) -> pd.Series:
    """Mutual information of each feature with the target, on a random sample.

    Missing values are filled with the column median (estimation only).

    Args:
        features: Feature table.
        target: Target aligned with ``features`` (rows with a missing target are dropped).
        sample: Number of rows sampled.
        seed: Sampling seed.

    Returns:
        MI per feature, highest first.
    """
    known = target.notna()
    data, y = features[known], target[known]
    rows = np.random.default_rng(seed).choice(len(data), size=min(sample, len(data)), replace=False)
    x = data.iloc[rows].fillna(data.median())
    scores = mutual_info_regression(x, y.iloc[rows], random_state=seed)
    return pd.Series(scores, index=features.columns).sort_values(ascending=False)


def binned_medians(feature: pd.Series, target: pd.Series, n_bins: int = 20) -> pd.DataFrame:
    """Median and quartiles of the target per quantile bin of a feature.

    Args:
        feature: Feature values.
        target: Target aligned with ``feature``.
        n_bins: Number of quantile bins.

    Returns:
        One row per bin: feature median, target median, 25 % and 75 % quantiles.
    """
    data = pd.DataFrame({"x": feature, "y": target}).dropna()
    data["bin"] = pd.qcut(data["x"], q=n_bins, duplicates="drop")
    grouped = data.groupby("bin", observed=True)
    return pd.DataFrame(
        {
            "x": grouped["x"].median(),
            "median": grouped["y"].median(),
            "q25": grouped["y"].quantile(0.25),
            "q75": grouped["y"].quantile(0.75),
        }
    ).reset_index(drop=True)


def redundancy_clusters(features: pd.DataFrame, threshold: float = 0.95) -> list[list[str]]:
    """Groups of features whose pairwise |Spearman ρ| exceeds a threshold.

    Args:
        features: Feature table.
        threshold: |ρ| above which two features are redundant.

    Returns:
        Clusters with at least two features, largest first.
    """
    usable = features.loc[:, features.nunique() > 1]
    rho = usable.rank().corr().abs().fillna(0).to_numpy()
    distance = np.clip(1 - rho, 0, None)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="complete")
    labels = fcluster(tree, t=1 - threshold, criterion="distance")
    clusters = pd.Series(usable.columns).groupby(labels).apply(list)
    return sorted([c for c in clusters if len(c) > 1], key=len, reverse=True)


def _lasso_predict(
    x_train: pd.DataFrame, y_train: np.ndarray, x_valid: pd.DataFrame
) -> tuple[np.ndarray, pd.Series]:
    """Standardised Lasso (median imputation and scaling learned on the training fold).

    Args:
        x_train: Training features.
        y_train: Training target.
        x_valid: Validation features.

    Returns:
        Validation predictions and the coefficients (on standardised inputs).
    """
    medians = x_train.median()
    train = x_train.fillna(medians)
    mean, std = train.mean(), train.std().replace(0, 1)
    model = Lasso(alpha=LASSO_ALPHA, max_iter=5000)
    model.fit((train - mean) / std, y_train)
    prediction = model.predict((x_valid.fillna(medians) - mean) / std)
    return prediction, pd.Series(model.coef_, index=x_train.columns)


def _lgb_predict(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_valid: pd.DataFrame,
    y_valid: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, lgb.Booster]:
    """LightGBM with early stopping on the validation fold (DEC-025).

    Args:
        x_train: Training features.
        y_train: Training target.
        x_valid: Validation features.
        y_valid: Validation target (early stopping only).
        seed: LightGBM seed.

    Returns:
        Validation predictions and the booster.
    """
    train_set = lgb.Dataset(x_train, y_train)
    valid_set = lgb.Dataset(x_valid, y_valid, reference=train_set)
    booster = lgb.train(
        {**LGB_PARAMS, "seed": seed},
        train_set,
        LGB_ROUNDS,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(LGB_EARLY_STOP, verbose=False)],
    )
    return booster.predict(x_valid, num_iteration=booster.best_iteration), booster


def quick_cv(
    bundle: DataBundle,
    features: pd.DataFrame,
    folds: Folds,
    groups: Mapping[str, str],
    model: str,
    importance: bool = False,
    seed: int = 0,
) -> dict[str, object]:
    """Spatial CV of a quick model on a feature table (EDA step 16, not a registered run).

    Args:
        bundle: Training bundle; ``features`` is aligned with ``bundle.daily``.
        features: Feature table aligned with ``bundle.daily`` rows.
        folds: Common folds.
        groups: Station → climate group.
        model: ``"lasso"`` or ``"lightgbm"``.
        importance: For LightGBM, also compute the permutation importance on each fold (increase
            of the validation MAE when a feature is shuffled).
        seed: Seed of LightGBM and of the permutations.

    Returns:
        ``metrics`` (summary as in ``lw aggregate``), ``oof`` (OOF frame), ``importance``
        (permutation importance, LightGBM only) and ``coefficients`` (Lasso only, mean over folds).

    Raises:
        ValueError: If ``model`` is unknown.
    """
    if model not in ("lasso", "lightgbm"):
        raise ValueError(f"model must be 'lasso' or 'lightgbm', got {model!r}")
    daily = bundle.daily.reset_index(drop=True)
    features = features.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    oof_parts, importances, coefficients = [], [], []
    for fold in range(folds.n_folds):
        train_mask = ~daily[STATION_COLUMN].isin(folds.validation_stations(fold))
        known = daily[DAILY_TARGET].notna()
        train_rows, valid_rows = train_mask & known, ~train_mask & known
        x_train, x_valid = features[train_rows], features[valid_rows]
        y_train = daily.loc[train_rows, DAILY_TARGET].to_numpy()
        y_valid = daily.loc[valid_rows, DAILY_TARGET].to_numpy()
        if model == "lasso":
            prediction, coef = _lasso_predict(x_train, y_train, x_valid)
            coefficients.append(coef)
        else:
            prediction, booster = _lgb_predict(x_train, y_train, x_valid, y_valid, seed)
            if importance:
                base = np.mean(np.abs(np.clip(prediction, 0, 24) - y_valid))
                scores = {}
                for column in features.columns:
                    shuffled = x_valid.copy()
                    shuffled[column] = rng.permutation(shuffled[column].to_numpy())
                    permuted = booster.predict(shuffled, num_iteration=booster.best_iteration)
                    scores[column] = np.mean(np.abs(np.clip(permuted, 0, 24) - y_valid)) - base
                importances.append(pd.Series(scores))
        oof_parts.append(
            pd.DataFrame(
                {
                    STATION_COLUMN: daily.loc[valid_rows, STATION_COLUMN].to_numpy(),
                    DATE_COLUMN: daily.loc[valid_rows, DATE_COLUMN].to_numpy(),
                    TRUE_COLUMN: y_valid,
                    PRED_COLUMN: np.clip(prediction, 0, 24),
                    "fold": fold,
                }
            )
        )
    oof = pd.concat(oof_parts, ignore_index=True)
    return {
        "metrics": summarise(oof, groups),
        "oof": oof,
        "importance": (
            pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
            if importances
            else None
        ),
        "coefficients": (
            pd.concat(coefficients, axis=1).mean(axis=1).sort_values(key=np.abs, ascending=False)
            if coefficients
            else None
        ),
    }


def raw_daily_table(bundle: DataBundle) -> pd.DataFrame:
    """Feature set (a): raw daily inputs and station descriptors.

    Args:
        bundle: Training bundle.

    Returns:
        Feature table aligned with ``bundle.daily``.
    """
    return daily_features(bundle)


def with_hourly_aggregates(bundle: DataBundle, base: pd.DataFrame) -> pd.DataFrame:
    """Feature set (b): set (a) plus generic daily summaries of the hourly inputs.

    Args:
        bundle: Training bundle.
        base: Feature set (a), aligned with ``bundle.daily``.

    Returns:
        Feature table aligned with ``bundle.daily``.
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    aggregates = (
        bundle.daily[keys]
        .reset_index(drop=True)
        .merge(hourly_aggregates(bundle.hourly), on=keys, how="left", validate="1:1")
    )
    return pd.concat([base.reset_index(drop=True), aggregates.drop(columns=keys)], axis=1)


def regime_indicator(dates: pd.Series, start: pd.Timestamp = REGIME_START) -> pd.Series:
    """Post-2018 regime indicator (D-years): 1 from ``start`` on, 0 before.

    Args:
        dates: Dates.
        start: First day of the new regime.

    Returns:
        Integer indicator aligned with ``dates``.
    """
    return (dates >= start).astype(int).rename("post_2018")


def restrict_rows(
    bundle: DataBundle, features: pd.DataFrame, keep: np.ndarray
) -> tuple[DataBundle, pd.DataFrame]:
    """Keep some daily rows for training and evaluation (features were built on all rows).

    Args:
        bundle: Training bundle.
        features: Feature table aligned with ``bundle.daily``.
        keep: Boolean mask over the daily rows.

    Returns:
        The bundle with the kept daily rows (hourly and stations unchanged) and the matching
        feature rows, both re-indexed.
    """
    daily = bundle.daily.reset_index(drop=True)[keep].reset_index(drop=True)
    kept = features.reset_index(drop=True)[keep].reset_index(drop=True)
    return DataBundle(daily, bundle.hourly, bundle.stations), kept


def score_table(
    results: Mapping[str, Mapping[str, object]],
    flags: pd.DataFrame,
    groups: Mapping[str, str],
    min_year: int = MAIN_METRIC_MIN_YEAR,
) -> pd.DataFrame:
    """Climate-balanced MAE of quick-CV results on all days, clean days and the main subset.

    The main subset (D-years) is the clean days of years ≥ ``min_year``: the same days for every
    variant, including variants trained on fewer years.

    Args:
        results: Name → :func:`quick_cv` result.
        flags: Output of :func:`sensor_flags`.
        groups: Station → climate group.
        min_year: First year of the main subset.

    Returns:
        One row per result: climate-balanced MAE on all scored days, on clean days and on the main
        subset, plus the bias and the outside-typology MAE on the main subset.
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    clean_keys = flags.loc[~flags["any_flag"], keys]
    rows = {}
    for name, result in results.items():
        oof = result["oof"]
        clean = oof.merge(clean_keys, on=keys)
        main = clean[pd.to_datetime(clean[DATE_COLUMN]).dt.year >= min_year]
        main_summary = summarise(main, groups)
        rows[name] = {
            "cb_mae_all": summarise(oof, groups)["climate_balanced_mae"],
            "cb_mae_clean": summarise(clean, groups)["climate_balanced_mae"],
            "cb_mae_main": main_summary["climate_balanced_mae"],
            "bias_main": main_summary["bias"],
            "outside_mae_main": main_summary["outside_mae"],
        }
    return pd.DataFrame(rows).T.astype(float)


def clean_residuals(oof: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """OOF rows of clean days with their residual (true − pred) and year.

    Args:
        oof: OOF frame.
        flags: Output of :func:`sensor_flags`.

    Returns:
        The clean OOF rows with ``residual`` and ``year`` columns.
    """
    keys = [STATION_COLUMN, DATE_COLUMN]
    clean = oof.merge(flags.loc[~flags["any_flag"], keys], on=keys)
    return clean.assign(
        residual=clean[TRUE_COLUMN] - clean[PRED_COLUMN],
        year=pd.to_datetime(clean[DATE_COLUMN]).dt.year,
    )


def yearly_residual_slopes(oof: pd.DataFrame, min_year: int = MAIN_METRIC_MIN_YEAR) -> pd.Series:
    """Per station: slope (h/year) of the yearly mean OOF residual (true − pred) from ``min_year``.

    Args:
        oof: OOF frame.
        min_year: First year used.

    Returns:
        Slope of each station with at least :data:`MIN_YEARS_FOR_SLOPE` years.
    """
    year = pd.to_datetime(oof[DATE_COLUMN]).dt.year.rename(YEAR_COLUMN)
    residual = (oof[TRUE_COLUMN] - oof[PRED_COLUMN])[year >= min_year]
    means = residual.groupby([oof[STATION_COLUMN], year]).mean().rename("residual").reset_index()
    slopes = {}
    for station, rows in means.groupby(STATION_COLUMN):
        if len(rows) >= MIN_YEARS_FOR_SLOPE:
            slopes[station] = float(np.polyfit(rows[YEAR_COLUMN], rows["residual"], 1)[0])
    return pd.Series(slopes, name="slope_h_per_year")
