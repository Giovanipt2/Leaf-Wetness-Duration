"""Computations of the exploratory data analysis (notebooks/01_eda.ipynb, PROJECT_DEFINITION §7).

One section per part of the notebook; every function is pure (frames in, frames out) so the
notebook only calls, shows and plots. Training data only, through the guarded loader; from the
test folder only the station list and row counts per year are read (no statistics, DEC-030).

Parts: A structure (steps 1–3), B target (4–6), C space (7–8), D time (9–13),
E relationships and features (14–16).
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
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
    "rg": (0, 4000),
    "par": (0, 2500),
    "v": (0, 40),
    "vx": (0, 70),
    "etpp": (0, 15),
}
"""Physically plausible ranges of daily variables (inclusive)."""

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
"""Physically plausible ranges of hourly variables (inclusive)."""

SPIKE_STEP = {"t": 8.0, "u": 40.0}
"""Hour-to-hour jump considered a spike (°C, %)."""

WET_HOUR_THRESHOLD = 0.5
"""Hourly wetness fraction from which an hour counts as wet."""

CONSTANT_RUN_DAYS = 7
"""Consecutive identical non-zero ``dh`` values that make a constant run suspicious."""

ZERO_RUN_DAYS = 30
"""Consecutive ``dh`` = 0 days worth reviewing (long dry spells are plausible in summer)."""

DRY_DAY_MIN_DH = 12.0
"""``dh`` considered high for a dry, sunny, dry-air day."""

DRY_DAY_MAX_UN = 40.0
"""Daily minimum humidity below which the air is dry (%)."""

RAINY_DAY_MIN_RR = 5.0
"""Daily rain above which a day is rainy (mm)."""

SUM_MISMATCH_HOURS = 2.0
"""|Σh − dh| above which daily and hourly targets disagree (hours)."""

FULL_DAY_HOURS = 24
"""Number of hours in a complete day."""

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


def missing_runs(daily: pd.DataFrame, column: str) -> pd.DataFrame:
    """Runs of consecutive missing days of a variable (whole periods vs scattered gaps).

    Days absent from the frame count as missing too.

    Args:
        daily: Daily frame.
        column: Variable to inspect.

    Returns:
        One row per run: station, first missing day, length in days.
    """
    runs = []
    for station, rows in daily.groupby(STATION_COLUMN):
        series = rows.set_index(DATE_COLUMN)[column]
        full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="D"))
        missing = full.isna().to_numpy()
        if not missing.any():
            continue
        change = np.r_[True, missing[1:] != missing[:-1]]
        run_id = np.cumsum(change)
        frame = pd.DataFrame({"run": run_id, "missing": missing, "day": full.index})
        for _, run in frame[frame["missing"]].groupby("run"):
            runs.append((station, run["day"].iloc[0], len(run)))
    return pd.DataFrame(runs, columns=[STATION_COLUMN, "start", "length_days"])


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
    """Candidate sensor-failure days (to be reviewed, not removed automatically).

    Flags: ``constant_run`` (≥ 7 identical consecutive non-zero ``dh``), ``long_zero_run``
    (≥ 30 consecutive days at 0 h), ``wet_dry_day`` (``dh`` ≥ 12 h on
    a day without rain whose minimum humidity is below 40 %), ``dry_rainy_day`` (``dh`` = 0 with
    ≥ 5 mm of rain), ``sum_mismatch`` (|Σh − dh| > 2 h on a complete hourly day) and
    ``h_out_of_range`` (an hourly ``h`` outside [0, 1]).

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
    flags["dry_rainy_day"] = (target == 0) & (daily["rr"] >= RAINY_DAY_MIN_RR)
    consistency = hourly_vs_daily(bundle).set_index([STATION_COLUMN, DATE_COLUMN])
    index = pd.MultiIndex.from_frame(flags[[STATION_COLUMN, DATE_COLUMN]])
    consistency = consistency.reindex(index)
    complete = consistency["h_hours"].to_numpy() == FULL_DAY_HOURS
    flags["sum_mismatch"] = complete & (consistency["diff"].abs().to_numpy() > SUM_MISMATCH_HOURS)
    flags["h_out_of_range"] = (consistency["h_max"].to_numpy() > 1) | (
        consistency["h_max"].to_numpy() < 0
    )
    flag_columns = [
        "constant_run",
        "long_zero_run",
        "wet_dry_day",
        "dry_rainy_day",
        "sum_mismatch",
        "h_out_of_range",
    ]
    flags["any_flag"] = flags[flag_columns].any(axis=1)
    return flags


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
