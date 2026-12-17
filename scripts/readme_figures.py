"""Generate the figures of ``README.md`` as PNG files (GitHub does not render PDF images).

Outputs in ``docs/figures/`` (generated, never edited by hand). Data figures read the raw training
folder; result figures read the out-of-fold predictions in ``runs/`` (local files, created by
``lw train``). No test data is read: the public leaderboard scores are typed in
:data:`LEADERBOARD`.

Usage::

    uv run python scripts/readme_figures.py            # every figure (about a minute)
    uv run python scripts/readme_figures.py diurnal_cycle regime_2018
"""

import argparse
import subprocess
from collections.abc import Callable
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from leafwet import eda
from leafwet.config import load_data_config
from leafwet.data.bundle import DataBundle
from leafwet.data.climate import load_station_groups
from leafwet.data.engineered import engineered_features
from leafwet.data.loaders import load_train_bundle
from leafwet.evaluation.compare import load_oof
from leafwet.evaluation.metrics import climate_balanced_mae, main_rows
from leafwet.inference import seed_runs
from leafwet.utils.io import read_json
from leafwet.utils.paths import resolve_repo_path
from leafwet.viz.style import (
    AXIS,
    CATEGORICAL,
    INK,
    INK_SECONDARY,
    SEQUENTIAL_CMAP,
    climate_color,
    new_figure,
)

OUTPUT_DIR = "docs/figures"
"""Folder of the README figures."""

PNG_DPI = 160
"""Resolution of the PNG files."""

MUTED = "#a9bccf"
"""Secondary marks (the highlighted entity takes a categorical hue)."""

BLUE, ORANGE, AQUA, RED = CATEGORICAL[0], CATEGORICAL[1], CATEGORICAL[2], CATEGORICAL[7]
"""Hues of the figures with one to three series."""

CLIMATES = {
    "1": "Mountain",
    "2": "Semi-continental",
    "3": "Degraded oceanic",
    "4": "Altered oceanic",
    "5": "Oceanic",
    "7": "South-west basin",
    "8": "Mediterranean",
}
"""English names of the climate types of the metric (Joly et al., 2010)."""

OVERSEAS = "Overseas and Corsica"
"""Name of the group outside the typology."""

EXAMPLE_STATION = "54113002"
"""Champenoux: the station whose final error is the closest to the median of the 39 stations."""

EXAMPLE_HOURS = ("2023-09-16", "2023-09-20")
"""Five days with dew nights, a rain event and a dry day."""

EXAMPLE_DAYS = ("2023-08-01", "2023-12-31")
"""Period of the predicted against measured figure."""

DEAD_SENSOR, STUCK_SENSOR = "97117001", "47038002"
"""Stations with the most days flagged as dead, and with the longest stuck-wet spell."""

HOUR_TICKS = (0, 5, 11, 17, 23)
"""Positions of the labelled hours (1, 6, 12, 18 and 24)."""

TCN = "dhruv_tcn_spatial_v1+dhruv_tcn_spatial_seeds12+yanis_tcn_spatial_seeds345"
TFT = "yanis_tft_spatial+yanis_tft_spatial_seeds34"
TCN_BIGRU = "yanis_hybrid_spatial"
GRU = "giovani_seq_gru_tune+giovani_seq_gru_seeds12+giovani_seq_gru_seeds34+giovani_seq_gru_seeds59"
LIGHTGBM = "giovani_gbdt_lgbm_s0_best"
FINAL = "giovani_ens_g2"
"""Members of the final ensemble with weights learned on the other folds (honest score)."""

PROGRESSION = (
    ("Median by climate and month", "baseline_median"),
    ("LightGBM, raw daily inputs", "baseline_lightgbm"),
    ("LightGBM, engineered features, tuned", LIGHTGBM),
    ("Hourly GRU (10 seeds)", GRU),
    ("Hourly TCN (6 seeds)", TCN),
    ("Hourly TCN-BiGRU (3 seeds)", TCN_BIGRU),
    ("Hourly TFT (5 seeds)", TFT),
    ("Final ensemble (14 networks)", FINAL),
)
"""(label, run spec) of the model progression."""

LEADERBOARD = (
    ("LightGBM", LIGHTGBM, 2.68969),
    ("TCN, 3 seeds", "dhruv_tcn_spatial_v1+dhruv_tcn_spatial_seeds12", 2.41622),
    ("GRU + LightGBM + TCN", "giovani_ens_e8_pp_map", 2.39848),
    ("First TCN + TFT + TCN-BiGRU", "yanis_ens_tcn_tft_hybrid", 2.37724),
    ("Final ensemble", FINAL, 2.36880),
)
"""(label, run spec, public score) of the successive Kaggle submissions."""


@cache
def training_data() -> DataBundle:
    """Raw training bundle (39 stations, test years excluded by the loader).

    Returns:
        The bundle.
    """
    return load_train_bundle(load_data_config().raw_dir)


@cache
def clean_days() -> pd.DataFrame:
    """Daily training rows whose target is not flagged as a sensor failure.

    Returns:
        The daily rows.
    """
    bundle = training_data()
    flags = eda.sensor_flags(bundle)
    keys = flags.loc[~flags["any_flag"], ["station_id", "date"]]
    return bundle.daily.merge(keys, on=["station_id", "date"])


@cache
def scored(spec: str) -> pd.DataFrame:
    """Out-of-fold rows of the ranking subset (clean days from 2019).

    Args:
        spec: Run spec (``experiment`` or ``a+b``).

    Returns:
        Rows with a known target.
    """
    return main_rows(load_oof(spec)).dropna(subset=["dh_true"])


def score(spec: str) -> float:
    """Ranking metric of a run spec.

    Args:
        spec: Run spec.

    Returns:
        Climate-balanced MAE (hours).
    """
    return climate_balanced_mae(scored(spec), load_station_groups())


def station_name(station: str) -> str:
    """Readable name of a training station.

    Args:
        station: Station identifier.

    Returns:
        Name in title case.
    """
    return str(training_data().stations.set_index("station_id").loc[station, "name"]).title()


def panel_title(axis: Axes, text: str) -> None:
    """Left-aligned panel title.

    Args:
        axis: Panel.
        text: Title.
    """
    axis.set_title(text, loc="left", fontsize=10)


def stations_and_seasons() -> Figure:
    """Mainland training stations by climate type, and mean wetness by month.

    Returns:
        The figure.
    """
    bundle, groups = training_data(), load_station_groups()
    figure, (left, right) = new_figure(width=10.5, height=4.3, ncols=2)
    stations = bundle.stations.assign(climate=bundle.stations["station_id"].map(groups))
    climatology = eda.monthly_climatology(bundle.daily, groups)
    for climate, name in CLIMATES.items():
        rows = stations[stations["climate"] == climate]
        color = climate_color(climate)
        left.scatter(
            rows["longitude"], rows["latitude"], s=46, color=color, edgecolor="white",
            linewidth=0.8, label=f"{name} ({len(rows)})", zorder=3,
        )  # fmt: skip
        right.plot(climatology.index, climatology[climate], color=color, marker="o", markersize=3)
    left.set_aspect(1 / np.cos(np.deg2rad(46)))
    left.set_xlabel("Longitude (°)")
    left.set_ylabel("Latitude (°)")
    panel_title(left, "(a) Mainland training stations by climate type")
    right.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    right.set_ylim(bottom=0)
    right.set_ylabel("Mean leaf wetness (h per day)")
    panel_title(right, "(b) Mean wetness by month")
    figure.legend(
        *left.get_legend_handles_labels(), loc="lower center", ncols=4, fontsize=8.5,
        bbox_to_anchor=(0.5, -0.13),
    )  # fmt: skip
    figure.tight_layout()
    return figure


def hourly_example() -> Figure:
    """Five days of hourly weather and wetness at one station.

    Returns:
        The figure.
    """
    hourly = training_data().hourly
    start, end = (pd.Timestamp(day) for day in EXAMPLE_HOURS)
    days = pd.to_datetime(hourly["date"])
    rows = hourly[(hourly["station_id"] == EXAMPLE_STATION) & days.between(start, end)]
    rows = rows.sort_values("hour_start")
    time = pd.to_datetime(rows["hour_start"])
    figure, axes = new_figure(width=10.5, height=4.8, nrows=3, sharex=True)
    width = pd.Timedelta(hours=1)
    axes[0].plot(time, rows["u"], color=BLUE)
    axes[0].axhline(90, color=INK_SECONDARY, linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("Humidity (%)")
    axes[1].bar(time, rows["rr"], width=width, align="edge", color=AQUA)
    axes[1].set_ylabel("Rain (mm)")
    axes[2].bar(time, rows["h"], width=width, align="edge", color=ORANGE)
    axes[2].set_ylabel("Wet fraction")
    axes[2].set_ylim(0, 1.45)
    for day, total in rows.groupby("date")["h"].sum().items():
        middle = pd.Timestamp(day) + pd.Timedelta(hours=12)
        axes[2].text(middle, 1.2, f"dh = {total:.1f} h", ha="center", fontsize=9, color=INK)
    for axis in axes:
        for day in pd.date_range(start, end + pd.Timedelta(days=1)):
            axis.axvline(day, color=AXIS, linewidth=0.9)
        axis.grid(visible=False, axis="x")
    middles = pd.date_range(start, end) + pd.Timedelta(hours=12)
    axes[2].set_xticks(middles, [f"{day:%d %b %Y}" for day in middles])
    axes[2].set_xlim(start, end + pd.Timedelta(days=1))
    panel_title(axes[0], f"{station_name(EXAMPLE_STATION)}: five days, hour by hour")
    figure.align_ylabels(axes)
    figure.tight_layout()
    return figure


def target_distribution() -> Figure:
    """Distribution of the daily target and of its hourly components.

    Returns:
        The figure.
    """
    bundle = training_data()
    daily, hourly = bundle.daily["dh"].dropna(), bundle.hourly["h"].dropna()
    hourly = hourly[hourly <= 1]
    figure, (left, right) = new_figure(width=10.5, height=3.2, ncols=2)
    counts, edges = np.histogram(daily.clip(0, 24), bins=np.arange(0, 24.51, 0.5))
    left.bar(edges[:-1], 100 * counts / len(daily), width=0.43, align="edge", color=BLUE)
    left.set_xticks(range(0, 25, 4))
    left.set_xlabel("Daily leaf wetness duration (h)")
    left.set_ylabel("Share of the days (%)")
    panel_title(left, "(a) Day: a spike at 0 h, then every duration")
    shares = [100 * np.mean(hourly == 0), 0.0, 100 * np.mean(hourly == 1)]
    shares[1] = 100 - shares[0] - shares[2]
    bars = right.bar(
        ["Fully dry", "Partly wet", "Fully wet"], shares, color=[MUTED, MUTED, BLUE], width=0.6
    )
    right.bar_label(bars, fmt="%.0f %%", padding=3, color=INK)
    right.set_ylim(0, 80)
    right.set_ylabel("Share of the hours (%)")
    right.grid(visible=False, axis="x")
    panel_title(right, "(b) Hour: almost binary")
    figure.tight_layout()
    return figure


def diurnal_cycle() -> Figure:
    """Mean wet fraction by hour, season and climate type.

    Returns:
        The figure.
    """
    profile = eda.diurnal_profile(training_data().hourly, load_station_groups())
    seasons = {"DJF": "Winter", "MAM": "Spring", "JJA": "Summer", "SON": "Autumn"}
    figure, axes = new_figure(width=11, height=4.4, nrows=2, ncols=4, sharex=True, sharey=True)
    for axis, (climate, name) in zip(
        axes.ravel(), [*CLIMATES.items(), ("outside", OVERSEAS)], strict=True
    ):
        table = profile[profile["climate"] == climate].pivot(
            index="season", columns="heure", values="h_mean"
        )
        image = axis.imshow(
            table.reindex(list(seasons)).to_numpy(), aspect="auto", cmap=SEQUENTIAL_CMAP,
            vmin=0, vmax=1,
        )  # fmt: skip
        axis.set_yticks(range(4), seasons.values())
        axis.set_xticks(HOUR_TICKS, [position + 1 for position in HOUR_TICKS])
        axis.grid(visible=False)
        panel_title(axis, name)
    for axis in axes[1]:
        axis.set_xlabel("Hour of the day (UTC)")
    axes[1, 3].set_xlabel("Hour of the day")
    figure.colorbar(image, ax=axes, shrink=0.75, label="Mean wet fraction of the hour")
    return figure


def physics_drivers() -> Figure:
    """Median wetness against the three most telling physical drivers.

    Returns:
        The figure.
    """
    bundle = training_data()
    features = engineered_features(bundle)
    target = bundle.daily["dh"].reset_index(drop=True)
    humid = bundle.daily["u9"].reset_index(drop=True)
    drivers = (
        (humid, "Hours with humidity ≥ 90 %", "(a) Humid air helps, but is not enough"),
        (
            features["dpd_night_mean"],
            "Night dew-point depression (°C)",
            "(b) Above 4.5 °C, leaves stay dry",
        ),
        (features["hours_since_rain"], "Hours since the last rain", "(c) Rain leaves a memory"),
    )
    figure, axes = new_figure(width=11, height=3.3, ncols=3, sharey=True)
    for axis, (values, label, title) in zip(axes, drivers, strict=True):
        bins = eda.binned_medians(values, target)
        axis.fill_between(bins["x"], bins["q25"], bins["q75"], color=BLUE, alpha=0.2, linewidth=0)
        axis.plot(bins["x"], bins["median"], color=BLUE, marker="o", markersize=3)
        axis.set_xlabel(label)
        axis.set_ylim(0, 24.5)
        axis.set_yticks(range(0, 25, 4))
        panel_title(axis, title)
    axes[0].set_ylabel("Wetness (h): median, middle 50 %")
    figure.tight_layout()
    return figure


def sensor_failures() -> Figure:
    """A dead sensor and a sensor stuck wet, with the flagged days.

    Returns:
        The figure.
    """
    bundle = training_data()
    flags = eda.sensor_flags(bundle)
    figure, axes = new_figure(width=10.5, height=4.2, nrows=2)
    for axis, station, text in zip(
        axes, (DEAD_SENSOR, STUCK_SENSOR), ("dead sensor, reads 0 h", "stuck wet"), strict=True
    ):
        rows = flags[flags["station_id"] == station].set_index("date")["dh"].asfreq("D")
        axis.plot(rows.index, rows, color=BLUE, linewidth=0.6)
        bad = flags[(flags["station_id"] == station) & flags["any_flag"]]
        axis.scatter(bad["date"], bad["dh"], s=7, color=RED, zorder=3, label="Flagged day")
        axis.set_ylabel("Wetness (h)")
        axis.set_ylim(-1, 25)
        axis.set_yticks(range(0, 25, 8))
        panel_title(axis, f"{station_name(station)}: {text}")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), fontsize=8.5, borderaxespad=0.2)
    figure.tight_layout()
    return figure


def regime_2018() -> Figure:
    """Wetness not explained by the weather: by quarter, and change at each station.

    Returns:
        The figure.
    """
    days = clean_days()
    residual = eda.ols_residual(days, ["u9", "um", "rr"])
    quarters = eda.period_anomaly(days, residual, "Q")
    shift = eda.regime_shift_by_station(days, residual).sort_values()
    figure, (left, right) = new_figure(width=10.5, height=3.5, ncols=2)
    after = quarters.index.start_time >= eda.REGIME_START
    left.bar(
        quarters.index.start_time, quarters, width=75, align="edge",
        color=np.where(after, BLUE, ORANGE),
    )  # fmt: skip
    left.axvline(eda.REGIME_START, color=INK_SECONDARY, linewidth=1, linestyle="--")
    left.text(
        eda.REGIME_START - pd.Timedelta(days=60), quarters.max(), "July 2018", ha="right",
        va="top", fontsize=9, color=INK_SECONDARY,
    )  # fmt: skip
    left.set_ylabel("Unexplained wetness (h)")
    panel_title(left, "(a) Network average, by quarter (2024 held out)")
    right.bar(range(len(shift)), shift, color=np.where(shift > 0, BLUE, ORANGE))
    right.axhline(shift.median(), color=INK_SECONDARY, linewidth=1, linestyle="--")
    right.text(0, shift.median() + 0.15, f"median +{shift.median():.1f} h", fontsize=9)
    right.set_xticks([])
    right.set_xlabel(f"{len(shift)} stations, sorted")
    right.set_ylabel("Change after July 2018 (h)")
    panel_title(right, f"(b) Higher at {int((shift > 0).sum())} of {len(shift)} stations")
    for axis in (left, right):
        axis.axhline(0, color=AXIS, linewidth=0.8)
        axis.grid(visible=False, axis="x")
    figure.tight_layout()
    print(f"regime: {(shift > 0).sum()} of {len(shift)} stations, median {shift.median():.2f} h")
    return figure


def station_offset() -> Figure:
    """Mean wetness of each station that its humid hours do not explain.

    Returns:
        The figure.
    """
    groups = load_station_groups()
    bias = eda.station_bias(training_data().daily)["mean_residual"].sort_values()
    climates = bias.index.map(groups)
    figure, axis = new_figure(width=10.5, height=3.3)
    axis.bar(range(len(bias)), bias, color=[climate_color(group) for group in climates])
    axis.axhline(0, color=AXIS, linewidth=0.8)
    axis.set_xticks([])
    axis.set_xlabel(f"{len(bias)} training stations, sorted")
    axis.set_ylabel("Offset (h)")
    axis.grid(visible=False, axis="x")
    for position, ha in ((0, "left"), (len(bias) - 1, "right")):
        value = bias.iloc[position]
        axis.annotate(
            f"{station_name(bias.index[position])} {value:+.1f} h", (position, value),
            textcoords="offset points", xytext=(12 if ha == "left" else -12, -2), ha=ha,
            va="center", fontsize=9, color=INK,
        )  # fmt: skip
    names = {**CLIMATES, "outside": OVERSEAS}
    handles = [plt.Rectangle((0, 0), 1, 1, color=climate_color(group)) for group in names]
    axis.legend(handles, names.values(), loc="upper left", fontsize=8, ncols=2)
    panel_title(axis, "Mean wetness not explained by the humid hours, by station")
    figure.tight_layout()
    return figure


def model_progression() -> Figure:
    """Ranking metric from the first baseline to the final model.

    Returns:
        The figure.
    """
    labels = [label for label, _ in PROGRESSION]
    scores = [score(spec) for _, spec in PROGRESSION]
    figure, axis = new_figure(width=8.5, height=3.5)
    colors = [MUTED] * (len(scores) - 1) + [BLUE]
    bars = axis.barh(labels, scores, color=colors, height=0.62)
    axis.bar_label(bars, fmt="%.2f h", padding=4, fontsize=9, color=INK)
    axis.invert_yaxis()
    axis.set_xlim(0, max(scores) * 1.1)
    axis.set_xlabel("MAE at unseen stations, 5-fold cross-validation (h)")
    axis.grid(visible=False, axis="y")
    panel_title(axis, "Error from the first baseline to the final model")
    print("progression:", dict(zip(labels, np.round(scores, 4), strict=True)))
    return figure


def seed_scores(spec: str) -> list[float]:
    """Ranking metric of every seed run of a spec.

    Args:
        spec: Run spec (``experiment`` or ``a+b``).

    Returns:
        One score per seed.
    """
    runs = [paths for experiment in spec.split("+") for paths in seed_runs(experiment)]
    return [read_json(paths.root / "eval/metrics.json")["cb_mae_main"] for paths in runs]


def averaging_and_leaderboard() -> Figure:
    """Effect of averaging seeds, and cross-validation against the public leaderboard.

    Returns:
        The figure.
    """
    figure, (left, right) = new_figure(width=10.5, height=3.8, ncols=2)
    models = (("GRU", GRU), ("TCN", TCN), ("TCN-BiGRU", TCN_BIGRU), ("TFT", TFT))
    for position, (_, spec) in enumerate(models):
        singles, averaged = seed_scores(spec), score(spec)
        left.plot([np.mean(singles), averaged], [position] * 2, color=AXIS, zorder=1)
        left.scatter(singles, [position] * len(singles), s=30, color=MUTED, zorder=2)
        left.scatter([averaged], [position], s=64, color=BLUE, zorder=3)
        left.text(averaged - 0.008, position, f"{averaged:.2f}", ha="right", va="center")
    left.set_yticks(range(len(models)), [name for name, _ in models])
    left.set_ylim(len(models) - 0.5, -0.5)
    left.set_xlim(2.34, 2.64)
    left.set_xlabel("Cross-validation MAE (h)")
    left.grid(visible=False, axis="y")
    left.scatter([], [], s=30, color=MUTED, label="One seed")
    left.scatter([], [], s=64, color=BLUE, label="Average of the seeds")
    left.legend(loc="lower right", fontsize=8.5)
    panel_title(left, "(a) Averaging seeds")
    points = [(label, score(spec), public) for label, spec, public in LEADERBOARD]
    limits = (2.33, 2.74)
    right.plot(limits, limits, color=INK_SECONDARY, linewidth=0.8, linestyle="--")
    right.scatter([p[1] for p in points], [p[2] for p in points], s=46, color=BLUE, zorder=3)
    for index, (label, x, y) in enumerate(points):
        alone = index == 0  # the other points are close together: labels in a column, with leaders
        position = (x - 0.012, y) if alone else (2.505, 2.515 - 0.04 * index)
        right.annotate(
            label,
            (x, y),
            xytext=position,
            ha="right" if alone else "left",
            va="center",
            fontsize=8.5,
            color=INK,
            arrowprops=None if alone else {"arrowstyle": "-", "color": AXIS, "lw": 0.8},
        )
    right.set_xlim(*limits)
    right.set_ylim(*limits)
    right.set_xlabel("Cross-validation MAE (h)")
    right.set_ylabel("Public leaderboard MAE (h)")
    panel_title(right, "(b) The leaderboard follows the validation")
    figure.tight_layout()
    print("cv / public:", [(p[0], round(p[1], 3), p[2]) for p in points])
    return figure


def error_by_climate() -> Figure:
    """MAE by climate type of three models.

    Returns:
        The figure.
    """
    groups = load_station_groups()
    models = (
        ("LightGBM, raw inputs", "baseline_lightgbm", MUTED),
        ("LightGBM, tuned", LIGHTGBM, ORANGE),
        ("Final ensemble", FINAL, BLUE),
    )
    table = pd.DataFrame(
        {
            label: (rows["dh_true"] - rows["dh_pred"]).abs().groupby(rows["station_id"]).mean()
            for label, spec, _ in models
            for rows in [scored(spec)]
        }
    )
    climate = table.index.map(groups)
    table = table.groupby(climate).mean().loc[list(CLIMATES)].sort_values("Final ensemble")
    counts = pd.Series(climate).value_counts()
    figure, axis = new_figure(width=8.5, height=3.6)
    for position, (_, row) in enumerate(table.iterrows()):
        axis.plot([row.min(), row.max()], [position] * 2, color=AXIS, zorder=1)
    for label, _, color in models:
        axis.scatter(table[label], range(len(table)), s=56, color=color, label=label, zorder=3)
    names = [
        f"{CLIMATES[c]} ({counts[c]} station{'s' if counts[c] > 1 else ''})" for c in table.index
    ]
    axis.set_yticks(range(len(table)), names)
    axis.set_xlabel("MAE (h)")
    axis.set_xlim(1.5, 3.8)
    axis.grid(visible=False, axis="y")
    axis.legend(loc="lower right", fontsize=8.5)
    panel_title(axis, "Error by climate type, at unseen stations")
    figure.tight_layout()
    return figure


def prediction_example() -> Figure:
    """Measured and predicted wetness at the station of median difficulty.

    Returns:
        The figure.
    """
    rows = load_oof(FINAL)
    days = pd.to_datetime(rows["date"])
    rows = rows[(rows["station_id"] == EXAMPLE_STATION) & days.between(*EXAMPLE_DAYS)]
    series = rows.assign(date=pd.to_datetime(rows["date"])).set_index("date").asfreq("D")
    figure, axis = new_figure(width=10.5, height=3.2)
    axis.bar(series.index, series["dh_true"], width=1.0, color=MUTED, label="Measured")
    axis.plot(series.index, series["dh_pred"], color=BLUE, linewidth=1.8, label="Predicted")
    axis.set_ylim(0, 24.5)
    axis.set_yticks(range(0, 25, 4))
    axis.set_xlim(*(pd.Timestamp(day) for day in EXAMPLE_DAYS))
    axis.set_ylabel("Leaf wetness (h per day)")
    months = pd.date_range(*EXAMPLE_DAYS, freq="MS")
    axis.set_xticks(months, [f"{month:%b %Y}" for month in months], ha="left")
    axis.grid(visible=False, axis="x")
    axis.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=8.5, borderaxespad=0.2)
    error = (series["dh_true"] - series["dh_pred"]).abs().mean()
    panel_title(axis, f"{station_name(EXAMPLE_STATION)}, never seen in training")
    figure.tight_layout()
    print(f"example: MAE {error:.2f} h over {series['dh_true'].notna().sum()} days")
    return figure


FIGURES: dict[str, Callable[[], Figure]] = {
    function.__name__: function
    for function in (
        stations_and_seasons,
        hourly_example,
        target_distribution,
        diurnal_cycle,
        physics_drivers,
        sensor_failures,
        regime_2018,
        station_offset,
        model_progression,
        averaging_and_leaderboard,
        error_by_climate,
        prediction_example,
    )
}
"""File name → drawing function."""

REPORT_FIGURE = "report/figures/results/error_analysis.pdf"
"""Figure of the report copied as ``error_analysis.png`` (needs ``pdftocairo``, from Poppler)."""


def copy_report_figure() -> None:
    """Render the error-analysis figure of the report as PNG."""
    target = resolve_repo_path(OUTPUT_DIR) / "error_analysis"
    command = ["pdftocairo", "-png", "-singlefile", "-r", str(PNG_DPI)]
    subprocess.run([*command, str(resolve_repo_path(REPORT_FIGURE)), str(target)], check=True)


def main() -> None:
    """Write the requested figures (default: all)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", metavar="figure", help=f"among {', '.join(FIGURES)}")
    names = parser.parse_args().names
    unknown = sorted(set(names) - set(FIGURES))
    if unknown:
        parser.error(f"unknown figures: {unknown}")
    folder = resolve_repo_path(OUTPUT_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    for name in names or FIGURES:
        figure = FIGURES[name]()
        figure.savefig(folder / f"{name}.png", dpi=PNG_DPI)
        plt.close(figure)
        print(f"wrote {folder / name}.png")
    if not names:
        copy_report_figure()


if __name__ == "__main__":
    main()
