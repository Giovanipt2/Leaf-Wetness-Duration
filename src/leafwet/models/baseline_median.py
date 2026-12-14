"""Baseline A: the median ``dh`` of the training stations, predicted for every day.

It is the floor of the internal competition: any useful model must beat it.
"""

import os
from typing import Any, Self

import numpy as np

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DAILY_TARGET
from leafwet.models.base import BaseModel
from leafwet.models.registry import register


@register("baseline_median")
class MedianModel(BaseModel):
    """Predict the median daily wetness duration of the training data."""

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Compute the training median.

        Args:
            train: Training bundle.
            valid: Unused.
            work_dir: Unused.

        Returns:
            The fitted model.

        Raises:
            ValueError: If the training bundle has no known target.
        """
        target = train.daily[DAILY_TARGET].dropna()
        if target.empty:
            raise ValueError("no known target in the training bundle")
        self.median_ = float(target.median())
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Return the training median for every day.

        Args:
            bundle: Days to predict.

        Returns:
            Constant predictions.
        """
        return np.full(len(bundle.daily), self.median_)

    def fit_info(self) -> dict[str, Any]:
        """Report the fitted constant.

        Returns:
            ``{"median": value}``.
        """
        return {"median": self.median_}

    def cost_info(self) -> dict[str, float | int | None]:
        """One learned constant, no computation per prediction.

        Returns:
            ``n_parameters`` = 1, ``flops_per_sample`` = 0.
        """
        return {"n_parameters": 1, "flops_per_sample": 0}
