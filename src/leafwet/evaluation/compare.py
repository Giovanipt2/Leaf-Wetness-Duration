"""Paired comparison of two runs (``lw compare``): is B really better than A? (DEC-055).

Both runs are scored on the same days (main subset, rows present and scored in both), so the
difference only comes from the predictions. The unit of uncertainty is the **station** (the test
is about unseen stations): the climate-balanced MAE is rebuilt from per-station MAEs, and a
bootstrap resamples stations with replacement **inside each climate type** (every type stays
present, as in the test). The single type-1 station is therefore never resampled away: its share
of the uncertainty is not captured, so intervals are a lower bound for that type.

Output: the two metrics, their difference B − A (negative = B better), a percentile interval of
the difference, the share of bootstrap replicates where B is better, and the per-type
differences. Seed-to-seed comparisons of the same configuration measure the noise floor used by
the greedy decisions (DEC-046).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from leafwet.data.climate import TEST_CLIMATE_GROUPS
from leafwet.data.constants import DATE_COLUMN, STATION_COLUMN
from leafwet.evaluation.metrics import GROUP_COLUMN, PRED_COLUMN, TRUE_COLUMN, main_rows

N_BOOTSTRAP = 2000
"""Bootstrap replicates."""

INTERVAL = (5.0, 95.0)
"""Percentiles of the reported interval (90 %)."""


@dataclass(frozen=True)
class Comparison:
    """Result of :func:`paired_comparison`.

    Attributes:
        metric_a: Climate-balanced MAE of run A on the common main-subset days.
        metric_b: Same for run B.
        difference: ``metric_b − metric_a`` (negative = B better).
        interval: Percentile interval of the difference.
        share_b_better: Share of bootstrap replicates with a negative difference.
        per_type: Per climate type: MAE of A, of B and the difference.
        n_days: Common scored days.
        n_stations: Stations compared.
    """

    metric_a: float
    metric_b: float
    difference: float
    interval: tuple[float, float]
    share_b_better: float
    per_type: pd.DataFrame
    n_days: int
    n_stations: int


def average_seed_predictions(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Mean OOF prediction over the seeds of a configuration (DEC-056).

    Training randomness is not covered by the station bootstrap, so greedy comparisons use the
    mean of 3 seeds, which divides that noise by about √3.

    Args:
        frames: OOF frames of the seeds (same configuration).

    Returns:
        One OOF frame on the days present in every seed; ``dh_pred`` is the mean.

    Raises:
        ValueError: If no frame is given.
    """
    if not frames:
        raise ValueError("no OOF frame to average")
    keys = [STATION_COLUMN, DATE_COLUMN]
    base = frames[0].drop(columns=[PRED_COLUMN])
    stacked = pd.concat([frame[[*keys, PRED_COLUMN]] for frame in frames], ignore_index=True)
    counts = stacked.groupby(keys)[PRED_COLUMN].agg(["mean", "size"]).reset_index()
    common = counts[counts["size"] == len(frames)].rename(columns={"mean": PRED_COLUMN})
    return base.merge(common[[*keys, PRED_COLUMN]], on=keys, how="inner")


def _station_errors(oof_a: pd.DataFrame, oof_b: pd.DataFrame) -> pd.DataFrame:
    """Per-station MAE of both runs on their common scored main-subset days.

    Args:
        oof_a: OOF frame of run A (with ``flagged``).
        oof_b: OOF frame of run B (with ``flagged``).

    Returns:
        One row per station: ``mae_a``, ``mae_b``, ``n_days``.

    Raises:
        ValueError: If a run has no ``flagged`` column or the runs share no scored day.
    """
    main_a, main_b = main_rows(oof_a), main_rows(oof_b)
    if main_a is None or main_b is None:
        raise ValueError("both runs need the 'flagged' column (re-run older runs, DEC-052)")
    keys = [STATION_COLUMN, DATE_COLUMN]
    merged = main_a[[*keys, TRUE_COLUMN, PRED_COLUMN]].merge(
        main_b[[*keys, PRED_COLUMN]], on=keys, suffixes=("_a", "_b"), validate="1:1"
    )
    merged = merged[merged[TRUE_COLUMN].notna()]
    if merged.empty:
        raise ValueError("the two runs share no scored day on the main subset")
    truth = merged[TRUE_COLUMN].to_numpy()
    merged["error_a"] = np.abs(merged[f"{PRED_COLUMN}_a"].to_numpy() - truth)
    merged["error_b"] = np.abs(merged[f"{PRED_COLUMN}_b"].to_numpy() - truth)
    return merged.groupby(STATION_COLUMN).agg(
        mae_a=("error_a", "mean"), mae_b=("error_b", "mean"), n_days=("error_a", "size")
    )


def _balanced(stations: pd.DataFrame, column: str) -> float:
    """Climate-balanced mean of a per-station column over the test climate types.

    Args:
        stations: Per-station table with a ``climate`` column.
        column: Column to average.

    Returns:
        Mean over the present test types of the mean over their stations.
    """
    inside = stations[stations[GROUP_COLUMN].isin(TEST_CLIMATE_GROUPS)]
    return float(inside.groupby(GROUP_COLUMN)[column].mean().mean())


def paired_comparison(
    oof_a: pd.DataFrame,
    oof_b: pd.DataFrame,
    groups: Mapping[str, str],
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> Comparison:
    """Compare two runs on the same days with a station bootstrap stratified by climate type.

    Args:
        oof_a: OOF frame of run A.
        oof_b: OOF frame of run B.
        groups: Station → climate group.
        n_bootstrap: Bootstrap replicates.
        seed: Seed of the resampling.

    Returns:
        The comparison.

    Raises:
        ValueError: If the runs cannot be compared, or no test climate type is present.
    """
    stations = _station_errors(oof_a, oof_b)
    stations[GROUP_COLUMN] = stations.index.map(groups)
    stations["delta"] = stations["mae_b"] - stations["mae_a"]
    inside = stations[stations[GROUP_COLUMN].isin(TEST_CLIMATE_GROUPS)]
    if inside.empty:
        raise ValueError("no station of a test climate type to compare")
    rng = np.random.default_rng(seed)
    by_type = [part["delta"].to_numpy() for _, part in inside.groupby(GROUP_COLUMN)]
    replicates = np.empty(n_bootstrap)
    for index in range(n_bootstrap):
        type_means = [
            rng.choice(deltas, size=len(deltas), replace=True).mean() for deltas in by_type
        ]
        replicates[index] = np.mean(type_means)
    per_type = inside.groupby(GROUP_COLUMN)[["mae_a", "mae_b", "delta"]].mean()
    metric_a, metric_b = _balanced(stations, "mae_a"), _balanced(stations, "mae_b")
    low, high = np.percentile(replicates, INTERVAL)
    return Comparison(
        metric_a=metric_a,
        metric_b=metric_b,
        difference=metric_b - metric_a,
        interval=(float(low), float(high)),
        share_b_better=float((replicates < 0).mean()),
        per_type=per_type,
        n_days=int(stations["n_days"].sum()),
        n_stations=len(stations),
    )
