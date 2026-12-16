"""Post-processing of predictions for the MAE (``lw postprocess``, phase A, DEC-060).

The MAE is minimised by the conditional **median**, and 27 % of the days are exactly 0 h; a
model whose outputs are pulled towards the mean (e.g. a sum of sigmoids trained with an
auxiliary cross-entropy) gains from a monotone correction learned on its out-of-fold
predictions:

* ``map``: predictions are cut into quantile bins; each bin's value is the **weighted median**
  of the truth (row weights of the ranking metric, :func:`~leafwet.evaluation.ensemble.
  row_weights`), made non-decreasing by pool-adjacent-violators on weighted medians, and
  interpolated linearly between bin centres;
* ``snap``: predictions below a threshold τ become 0 h (τ chosen on a grid);
* ``both``: ``map`` then ``snap``.

Everything is fitted on the main subset (clean days ≥ 2019, test types) and, for the honest
OOF, on the other folds only; the final correction (fitted on every fold) is applied to the
test file.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from leafwet.evaluation.ensemble import FOLD_COLUMN, row_weights
from leafwet.evaluation.metrics import PRED_COLUMN, TRUE_COLUMN

METHODS = ("map", "snap", "both")
"""Accepted post-processing methods."""

N_BINS = 40
"""Quantile bins of the median map."""

SNAP_GRID = np.round(np.arange(0.0, 3.01, 0.1), 2)
"""Candidate thresholds (hours) of the snap to 0 h."""

MIN_DH = 0.0
"""Smallest possible value."""

MAX_DH = 24.0
"""Largest possible value."""


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median (lower median on ties).

    Args:
        values: Values.
        weights: Non-negative weights (not all 0).

    Returns:
        The weighted median.
    """
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


@dataclass(frozen=True)
class MedianMap:
    """Monotone piecewise-linear map from a prediction to the conditional median.

    Attributes:
        centres: Increasing bin centres (median prediction of each pooled bin).
        values: Non-decreasing corrected value at each centre.
    """

    centres: np.ndarray
    values: np.ndarray

    def apply(self, predictions: np.ndarray) -> np.ndarray:
        """Corrected predictions (constant beyond the first and last centres).

        Args:
            predictions: Raw predictions.

        Returns:
            Corrected predictions in [0, 24].
        """
        corrected = np.interp(predictions, self.centres, self.values)
        return np.clip(corrected, MIN_DH, MAX_DH)


def fit_median_map(
    predictions: np.ndarray, truth: np.ndarray, weights: np.ndarray, n_bins: int = N_BINS
) -> MedianMap:
    """Fit the monotone median map on rows with a positive weight.

    Args:
        predictions: Out-of-fold predictions.
        truth: Targets.
        weights: Row weights (0 = ignored).
        n_bins: Number of quantile bins.

    Returns:
        The map.
    """
    keep = weights > 0
    p, y, w = predictions[keep], truth[keep], weights[keep]
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    blocks = []
    for index in np.unique(bins):
        rows = bins == index
        blocks.append([float(np.median(p[rows])), weighted_median(y[rows], w[rows]), rows])
    merged: list[list] = []
    for block in blocks:
        merged.append(block)
        while len(merged) > 1 and merged[-2][1] > merged[-1][1]:
            last, previous = merged.pop(), merged.pop()
            rows = previous[2] | last[2]
            merged.append([float(np.median(p[rows])), weighted_median(y[rows], w[rows]), rows])
    centres = np.array([block[0] for block in merged])
    values = np.maximum.accumulate(np.array([block[1] for block in merged]))
    return MedianMap(centres, values)


def fit_snap(predictions: np.ndarray, truth: np.ndarray, weights: np.ndarray) -> float:
    """Threshold below which predicting 0 h minimises the weighted MAE.

    Args:
        predictions: Out-of-fold predictions.
        truth: Targets.
        weights: Row weights.

    Returns:
        The threshold (hours; 0 means no snap).
    """
    keep = weights > 0
    p, y, w = predictions[keep], truth[keep], weights[keep]
    losses = [float((w * np.abs(np.where(p < tau, 0.0, p) - y)).sum()) for tau in SNAP_GRID]
    return float(SNAP_GRID[int(np.argmin(losses))])


@dataclass(frozen=True)
class PostProcessor:
    """A fitted post-processing.

    Attributes:
        method: ``map``, ``snap`` or ``both``.
        median_map: The map (None for ``snap``).
        threshold: The snap threshold (0 for ``map``).
    """

    method: str
    median_map: MedianMap | None
    threshold: float

    def apply(self, predictions: np.ndarray) -> np.ndarray:
        """Corrected predictions.

        Args:
            predictions: Raw predictions.

        Returns:
            Corrected predictions in [0, 24].
        """
        values = np.asarray(predictions, dtype=float)
        if self.median_map is not None:
            values = self.median_map.apply(values)
        if self.threshold > 0:
            values = np.where(values < self.threshold, 0.0, values)
        return np.clip(values, MIN_DH, MAX_DH)


def fit_postprocessor(frame: pd.DataFrame, groups: Mapping[str, str], method: str) -> PostProcessor:
    """Fit a post-processing on OOF rows (main subset, ranking-metric row weights).

    Args:
        frame: OOF rows (``station_id``, ``date``, ``dh_true``, ``dh_pred``, ``flagged``).
        groups: Station → climate group.
        method: ``map``, ``snap`` or ``both``.

    Returns:
        The fitted post-processing.

    Raises:
        ValueError: If the method is unknown.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    predictions = frame[PRED_COLUMN].to_numpy(dtype=float)
    truth = np.nan_to_num(frame[TRUE_COLUMN].to_numpy(dtype=float))
    weights = row_weights(frame, groups)
    median_map = fit_median_map(predictions, truth, weights) if method != "snap" else None
    mapped = median_map.apply(predictions) if median_map is not None else predictions
    threshold = fit_snap(mapped, truth, weights) if method != "map" else 0.0
    return PostProcessor(method, median_map, threshold)


def nested_postprocess(
    oof: pd.DataFrame, groups: Mapping[str, str], method: str
) -> tuple[pd.DataFrame, PostProcessor, dict[int, float]]:
    """Honest post-processed OOF: fold ``k`` is corrected by a fit on the other folds.

    Args:
        oof: OOF frame with ``fold``.
        groups: Station → climate group.
        method: ``map``, ``snap`` or ``both``.

    Returns:
        The corrected OOF, the final post-processor (fitted on every fold) and the snap
        threshold of each fold.
    """
    corrected = oof[PRED_COLUMN].to_numpy(dtype=float).copy()
    thresholds = {}
    folds = oof[FOLD_COLUMN].to_numpy()
    for fold in sorted(np.unique(folds)):
        processor = fit_postprocessor(oof[folds != fold], groups, method)
        corrected[folds == fold] = processor.apply(corrected[folds == fold])
        thresholds[int(fold)] = processor.threshold
    final = fit_postprocessor(oof, groups, method)
    return oof.assign(**{PRED_COLUMN: corrected}), final, thresholds
