"""Gain importance of the features of a LightGBM experiment (report table and figure).

For each completed seed run of the experiment, the final model is trained exactly as ``lw
predict`` does (run configuration, training length = CV median of the best iterations, all
training stations, common contract) — **training data only**: the test files are never read.
The total split gain of every feature is normalised to a share of the model's total gain, then
averaged over the seeds; the spread (min–max over the seeds) is kept.

Correlated features share their gain (a tree picks one of two near-copies), so the importance of
a single feature understates its information; the sum over **feature groups** is the more robust
reading and is reported alongside.

Usage::

    uv run python scripts/feature_importance.py --experiment giovani_gbdt_lgbm_s5_combined

Outputs (generated: never edit by hand):

* ``report/tables/<experiment>_importance.csv`` — one row per feature;
* ``report/tables/<experiment>_importance_groups.csv`` — one row per group;
* ``report/figures/models/<experiment>_importance.pdf`` (and ``.png``) — groups and top features.
"""

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from leafwet.config import load_data_config  # noqa: E402
from leafwet.data.loaders import load_train_bundle  # noqa: E402
from leafwet.data.prepare import days_in, mask_targets, prepare_training  # noqa: E402
from leafwet.inference import final_config, seed_runs  # noqa: E402
from leafwet.models.registry import get_model_class  # noqa: E402
from leafwet.registry.run import read_meta  # noqa: E402
from leafwet.utils.paths import resolve_repo_path  # noqa: E402
from leafwet.utils.seeding import seed_everything  # noqa: E402

TABLE_DIR = Path("report/tables")
"""Folder of the generated tables."""

FIGURE_DIR = Path("report/figures/models")
"""Folder of the generated figures."""

TOP_FEATURES = 25
"""Number of single features shown in the figure."""

GROUP_RULES: tuple[tuple[str, str], ...] = (
    (r"^prevnight_", "Previous-night window"),
    (r"^nextnight_", "Evening window (sunset → 24 h)"),
    (r"_lag\d+$", "Lags D−1, D−2"),
    (r"_ewm_prev$", "Smoothed previous days"),
    (r"^(doy_sin|doy_cos|day_length)$", "Calendar"),
    (r"^(latitude|longitude|altitude)$", "Site"),
    (r"^post_2018$", "Regime indicator"),
    (r"^(tx_minus_tn|ux_minus_un|clearness)$", "Extra physics"),
    (
        r"^(td_mean|dpd_|rh9[05]_|rain_hours|calm_night|vpd_|dew_fav|night_hours|"
        r"rh90_longest|hours_since_rain|rad_cooling|n_hours)",
        "Physics of the hours of D",
    ),
)
"""(regular expression, group) pairs, first match wins; unmatched = raw daily input."""

RAW_GROUP = "Raw daily inputs"
"""Group of the features no rule matches."""

BAR_COLOR = "#2a6f97"
"""Single hue of the bars (magnitude, one series)."""

SPREAD_COLOR = "#1b1b1b"
"""Colour of the seed min–max whiskers."""

LABEL_GAP = 0.01
"""Gap between a whisker's end and its value label, as a share of the panel's largest bar."""


def feature_group(name: str) -> str:
    """Group of a feature, from its name.

    Args:
        name: Feature column name.

    Returns:
        The first matching group of :data:`GROUP_RULES`, else :data:`RAW_GROUP`.
    """
    for pattern, group in GROUP_RULES:
        if re.search(pattern, name):
            return group
    return RAW_GROUP


def seed_importances(experiment: str) -> pd.DataFrame:
    """Train the final model of every seed and return its gain shares.

    Args:
        experiment: LightGBM experiment name.

    Returns:
        One column per seed, one row per feature: share of the model's total gain.
    """
    data_config = load_data_config()
    raw_train = load_train_bundle(data_config.raw_dir)
    shares = {}
    for paths in seed_runs(experiment):
        config = final_config(paths)
        seed = int((read_meta(paths) or {})["seed"])
        prepared = prepare_training(raw_train, data_config, config.data)
        train = mask_targets(prepared.bundle, days_in(prepared.bundle.daily, prepared.hidden))
        seed_everything(seed)
        model = get_model_class(config.name)(config.params, config.flags, seed)
        model.fit(train, None, work_dir=None)
        gain = model.booster_.feature_importance(importance_type="gain")
        names = model.booster_.feature_name()
        shares[f"seed_{seed}"] = pd.Series(gain / gain.sum(), index=names)
        print(f"seed {seed}: {len(names)} features, {model.booster_.num_trees()} trees")
    return pd.DataFrame(shares)


def summarise(shares: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and spread of the gain shares, per feature and per group.

    Args:
        shares: Output of :func:`seed_importances`.

    Returns:
        ``(features, groups)``: each with ``share`` (mean over seeds), ``share_min`` and
        ``share_max``, sorted by decreasing share; features also carry their ``group``.
    """
    groups_of = shares.index.map(feature_group)
    per_group = shares.groupby(groups_of).sum()
    tables = []
    for frame in (shares, per_group):
        tables.append(
            pd.DataFrame(
                {
                    "share": frame.mean(axis=1),
                    "share_min": frame.min(axis=1),
                    "share_max": frame.max(axis=1),
                }
            ).sort_values("share", ascending=False)
        )
    features, groups = tables
    features.insert(0, "group", features.index.map(feature_group))
    features.index.name, groups.index.name = "feature", "group"
    return features, groups


def _bars(axis: plt.Axes, table: pd.DataFrame, title: str) -> None:
    """Draw horizontal bars of gain shares with seed min–max whiskers.

    Args:
        axis: Target axes.
        table: Rows to draw (``share``, ``share_min``, ``share_max``), largest first.
        title: Panel title.
    """
    positions = np.arange(len(table))[::-1]
    shares = table["share"].to_numpy() * 100
    spread = np.vstack(
        [
            shares - table["share_min"].to_numpy() * 100,
            table["share_max"].to_numpy() * 100 - shares,
        ]
    )
    axis.barh(positions, shares, height=0.7, color=BAR_COLOR)
    axis.errorbar(shares, positions, xerr=spread, fmt="none", ecolor=SPREAD_COLOR, lw=0.8)
    axis.set_yticks(positions, table.index)
    axis.set_xlabel("Share of total split gain (%)")
    axis.set_title(title, loc="left", fontsize=10)
    axis.grid(axis="x", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    label_offset = LABEL_GAP * shares.max()
    ends = shares + spread[1]
    for position, value, end in zip(positions, shares, ends, strict=True):
        axis.text(end + label_offset, position, f"{value:.1f}", va="center", fontsize=7)


def plot(features: pd.DataFrame, groups: pd.DataFrame, experiment: str, stem: Path) -> None:
    """Write the two-panel figure (groups, top features) as PDF and PNG.

    Args:
        features: Per-feature table of :func:`summarise`.
        groups: Per-group table of :func:`summarise`.
        experiment: Experiment name (subtitle).
        stem: Output path without extension.
    """
    figure, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(7.5, 10),
        gridspec_kw={"height_ratios": [len(groups), TOP_FEATURES]},
        constrained_layout=True,
    )
    _bars(top, groups, "Feature groups (sum of the shares)")
    _bars(bottom, features.head(TOP_FEATURES), f"Top {TOP_FEATURES} features")
    figure.suptitle(
        f"LightGBM gain importance — {experiment} (mean of the seeds, whiskers: min–max)",
        fontsize=10,
    )
    for suffix in (".pdf", ".png"):
        figure.savefig(stem.with_suffix(suffix), dpi=200)
    plt.close(figure)


def main() -> None:
    """Parse the arguments, compute the importances and write the table and figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", required=True, help="LightGBM experiment name")
    args = parser.parse_args()
    shares = seed_importances(args.experiment)
    features, groups = summarise(shares)
    table_dir = resolve_repo_path(TABLE_DIR)
    figure_dir = resolve_repo_path(FIGURE_DIR)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(table_dir / f"{args.experiment}_importance.csv", float_format="%.5f")
    groups.to_csv(table_dir / f"{args.experiment}_importance_groups.csv", float_format="%.5f")
    plot(features, groups, args.experiment, figure_dir / f"{args.experiment}_importance")
    print(groups.round(4).to_string())
    print(features.head(TOP_FEATURES).round(4).to_string())


if __name__ == "__main__":
    main()
