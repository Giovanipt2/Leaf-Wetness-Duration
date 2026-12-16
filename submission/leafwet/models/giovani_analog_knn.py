"""Analog model: k nearest neighbours in weather space (task C, TEAM_GUIDE §8, DEC-061).

For each day to predict, the *k* training days whose weather looks the most like it are found
(always days of **other** stations: the predicted stations have no target, in the spatial CV as
on the test) and the **weighted median** of their ``dh`` is predicted — the median because the
metric is the MAE. No fitted parameters beyond the scaling: a different inductive bias from the
GBDTs and the networks, hence diversity for the ensemble.

Features: a short list of the family-B feature table (:func:`~leafwet.data.build.build_features`,
``params.features``); ``log1p`` on the skewed rain columns; median imputation and
standardisation learned in ``fit``; each standardised column multiplied by the weight of its
group (``params.group_weights``: humidity, rain, night, calendar, site), which acts as a learned
distance. The ``site`` group gives more weight to neighbours from similar stations (altitude,
coordinates), the legitimate way to borrow a station's calibration from stations like it.
"""

import os
from typing import Any, Self

import numpy as np
from sklearn.neighbors import NearestNeighbors

from leafwet.data.build import FeatureOptions, build_features
from leafwet.data.bundle import DataBundle
from leafwet.data.climate import prediction_groups
from leafwet.data.constants import DAILY_TARGET
from leafwet.models.base import BaseModel
from leafwet.models.fallback import MonthClimateMedian
from leafwet.models.registry import register
from leafwet.utils.threads import default_num_threads

FEATURE_GROUPS: dict[str, str] = {
    "u9": "humidity",
    "um": "humidity",
    "rh90_hours_night": "humidity",
    "rh90_longest_run": "humidity",
    "dpd_night_mean": "humidity",
    "dpd_min": "humidity",
    "vpd_min": "humidity",
    "rain_hours": "rain",
    "hours_since_rain": "rain",
    "rr": "rain",
    "rr_lag1": "rain",
    "calm_night_hours": "night",
    "rad_cooling": "night",
    "doy_sin": "calendar",
    "doy_cos": "calendar",
    "day_length": "calendar",
    "altitude": "site",
    "latitude": "site",
    "longitude": "site",
}
"""Group of each candidate feature (a feature absent from the mapping gets weight 1)."""

LOG_COLUMNS = frozenset({"rr", "rain_hours", "hours_since_rain", "rr_lag1"})
"""Skewed columns transformed with ``log1p`` before scaling."""

QUERY_BATCH = 5000
"""Days queried at once (bounds memory)."""

DISTANCE_EPSILON = 1e-6
"""Added to distances before inverting them (exact duplicates)."""

MIN_STD = 1e-6
"""Lower bound of a standard deviation."""


def weighted_median_rows(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted median of each row.

    Args:
        values: ``[n, k]`` neighbour targets.
        weights: ``[n, k]`` non-negative weights (each row with a positive sum).

    Returns:
        ``[n]`` weighted medians (lower median on ties).
    """
    order = np.argsort(values, axis=1)
    sorted_values = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    half = cumulative[:, -1:] / 2
    position = np.argmax(cumulative >= half, axis=1)
    return sorted_values[np.arange(len(values)), position]


@register("giovani_analog_knn")
class AnalogKNN(BaseModel):
    """Weighted median of the ``dh`` of the most similar training days."""

    def _matrix(self, bundle: DataBundle) -> np.ndarray:
        """Scaled, imputed, group-weighted feature matrix of a bundle.

        Args:
            bundle: Data to describe.

        Returns:
            ``[n_days, n_features]`` float matrix (no NaN).
        """
        table = build_features(bundle, FeatureOptions()).reindex(columns=self.columns_)
        for column in self.columns_:
            if column in LOG_COLUMNS:
                table[column] = np.log1p(table[column].clip(lower=0))
        values = table.to_numpy(dtype=float)
        values = np.where(np.isnan(values), self.medians_, values)
        return (values - self.means_) / self.stds_ * self.weights_

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Store the scaled training days with a known target and index them.

        Args:
            train: Training bundle (hidden targets are NaN).
            valid: Unused (no early stopping).
            work_dir: Unused.

        Returns:
            The fitted model.

        Raises:
            ValueError: If a listed feature does not exist or no training day has a target.
        """
        table = build_features(train, FeatureOptions())
        requested = list(self.params.get("features", list(FEATURE_GROUPS)))
        missing = [column for column in requested if column not in table]
        if missing:
            raise ValueError(f"unknown features {missing}")
        self.columns_ = requested
        table = table[requested].copy()
        for column in requested:
            if column in LOG_COLUMNS:
                table[column] = np.log1p(table[column].clip(lower=0))
        values = table.to_numpy(dtype=float)
        self.medians_ = np.nan_to_num(np.nanmedian(values, axis=0))
        filled = np.where(np.isnan(values), self.medians_, values)
        self.means_ = filled.mean(axis=0)
        self.stds_ = np.maximum(filled.std(axis=0), MIN_STD)
        group_weights = dict(self.params.get("group_weights", {}))
        self.weights_ = np.array(
            [float(group_weights.get(FEATURE_GROUPS.get(c, ""), 1.0)) for c in requested]
        )
        known = train.daily[DAILY_TARGET].notna().to_numpy()
        if not known.any():
            raise ValueError("no training day with a known target")
        scaled = (filled - self.means_) / self.stds_ * self.weights_
        self.targets_ = train.daily[DAILY_TARGET].to_numpy(dtype=float)[known]
        self.k_ = min(int(self.params.get("n_neighbors", 50)), int(known.sum()))
        self.index_ = NearestNeighbors(
            n_neighbors=self.k_,
            metric=str(self.params.get("metric", "euclidean")),
            n_jobs=default_num_threads(),
        ).fit(scaled[known])
        self.n_stored_ = int(known.sum())
        self.fallback_ = MonthClimateMedian(prediction_groups()).fit(train.daily)
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Weighted median of the neighbours' ``dh``.

        Args:
            bundle: Days to predict.

        Returns:
            Predictions aligned with ``bundle.daily``.
        """
        matrix = self._matrix(bundle)
        distance_weighting = self.params.get("weighting", "distance") == "distance"
        predictions = np.empty(len(matrix))
        for start in range(0, len(matrix), QUERY_BATCH):
            distances, indices = self.index_.kneighbors(matrix[start : start + QUERY_BATCH])
            weights = (
                1.0 / (distances + DISTANCE_EPSILON)
                if distance_weighting
                else np.ones_like(distances)
            )
            predictions[start : start + QUERY_BATCH] = weighted_median_rows(
                self.targets_[indices], weights
            )
        return self.fallback_.fill(predictions, bundle.daily.reset_index(drop=True))

    def fit_info(self) -> dict[str, Any]:
        """Nothing to carry to the final model (no early stopping).

        Returns:
            An empty mapping.
        """
        return {}

    def cost_info(self) -> dict[str, float | int | None]:
        """Stored values and the distance computations of a brute-force query (upper bound).

        Returns:
            ``n_parameters`` and ``flops_per_sample``.
        """
        size = self.n_stored_ * len(self.columns_)
        return {"n_parameters": size, "flops_per_sample": size}


__all__ = ["FEATURE_GROUPS", "AnalogKNN", "weighted_median_rows"]
