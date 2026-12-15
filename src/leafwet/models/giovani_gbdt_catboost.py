"""Family B: daily CatBoost on our feature engineering (Giovani's track, DEC-047, DEC-054).

Same inputs, loss and sample weights as :mod:`leafwet.models.giovani_gbdt_lgbm`; CatBoost's
symmetric (oblivious) trees and ordered boosting make it err differently from LightGBM, which is
what an ensemble needs. Early stopping on the validation bundle (main subset, DEC-052) with
``use_best_model``, always on the climate-balanced MAE whatever the loss (DEC-055); the final
model trains ``iterations`` trees.

``params``: ``iterations``, ``early_stopping_rounds`` and every other CatBoost parameter
(``learning_rate``, ``depth``, ``l2_leaf_reg``…), plus ``features``, ``loss``, ``huber_delta``,
``weights``, ``outside_weight``.
"""

import os
from typing import Any, Self

import catboost
import numpy as np
import pandas as pd

from leafwet.data.build import FeatureOptions, build_features
from leafwet.data.bundle import DataBundle
from leafwet.data.climate import load_station_groups, prediction_groups
from leafwet.data.constants import DAILY_TARGET, STATION_COLUMN
from leafwet.models.base import BaseModel
from leafwet.models.fallback import MonthClimateMedian
from leafwet.models.registry import register
from leafwet.training.objectives import (
    LOSS_KEYS,
    catboost_loss,
    sample_weights,
    validation_weights,
)
from leafwet.utils.threads import env_num_threads

LOOP_KEYS = frozenset({"early_stopping_rounds", "features"}) | LOSS_KEYS
"""Parameters consumed by this module, not passed to CatBoost."""

DEFAULT_ITERATIONS = 3000
"""Maximum number of trees when ``iterations`` is absent."""

ALL_THREADS = -1
"""CatBoost's value for 'use every core' (fastest when alone, DEC-055)."""

EARLY_STOPPING_METRIC = "MAE"
"""Validation metric of early stopping (the MAE, whatever the training loss; DEC-055)."""


@register("giovani_gbdt_catboost")
class GBDTCatBoost(BaseModel):
    """Daily CatBoost with configurable features, loss and sample weights."""

    def _catboost_params(self) -> dict[str, Any]:
        """CatBoost parameters with the loss, the seed and quiet settings.

        Returns:
            Keyword arguments of ``catboost.CatBoostRegressor``.
        """
        params = {key: value for key, value in self.params.items() if key not in LOOP_KEYS}
        params.setdefault("iterations", DEFAULT_ITERATIONS)
        params.update(
            loss_function=catboost_loss(self.params),
            eval_metric=EARLY_STOPPING_METRIC,
            random_seed=self.seed,
            thread_count=params.get("thread_count", env_num_threads() or ALL_THREADS),
            verbose=False,
            allow_writing_files=False,
        )
        return params

    def _features(self, bundle: DataBundle) -> pd.DataFrame:
        """Feature table with the columns learned in ``fit``.

        Args:
            bundle: Data to describe.

        Returns:
            Features aligned with ``bundle.daily``.
        """
        return build_features(bundle, self.options_).reindex(columns=self.feature_names_)

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Train, with early stopping on ``valid`` when given.

        Args:
            train: Training bundle (hidden targets are NaN).
            valid: Validation bundle for early stopping (None for the final model).
            work_dir: Unused.

        Returns:
            The fitted model.
        """
        self.options_ = FeatureOptions.from_params(self.params.get("features"))
        features = build_features(train, self.options_)
        self.feature_names_ = list(features.columns)
        known = train.daily[DAILY_TARGET].notna().to_numpy()
        weights = sample_weights(
            train.daily[STATION_COLUMN].to_numpy()[known], load_station_groups(), self.params
        )
        self.model_ = catboost.CatBoostRegressor(**self._catboost_params())
        fit_args: dict[str, Any] = {}
        if valid is not None and self.params.get("early_stopping_rounds"):
            valid_known = valid.daily[DAILY_TARGET].notna().to_numpy()
            eval_pool = catboost.Pool(
                self._features(valid)[valid_known],
                valid.daily[DAILY_TARGET].to_numpy()[valid_known],
                weight=validation_weights(
                    valid.daily[STATION_COLUMN].to_numpy()[valid_known], load_station_groups()
                ),
            )
            fit_args = {
                "eval_set": eval_pool,
                "early_stopping_rounds": int(self.params["early_stopping_rounds"]),
                "use_best_model": True,
            }
        self.model_.fit(
            features[known],
            train.daily[DAILY_TARGET].to_numpy()[known],
            sample_weight=weights,
            **fit_args,
        )
        best = self.model_.get_best_iteration()
        self.best_iteration_ = int(best) + 1 if best is not None else self.model_.tree_count_
        self.fallback_ = MonthClimateMedian(prediction_groups()).fit(train.daily)
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict (best model kept by CatBoost); fill any gap with the fallback.

        Args:
            bundle: Days to predict.

        Returns:
            Predictions aligned with ``bundle.daily``.
        """
        raw = self.model_.predict(self._features(bundle))
        return self.fallback_.fill(raw, bundle.daily.reset_index(drop=True))

    def fit_info(self) -> dict[str, Any]:
        """Report the best iteration (its median across folds feeds the final model).

        Returns:
            ``{"best_iteration": n, "n_features": k}``.
        """
        return {"best_iteration": self.best_iteration_, "n_features": len(self.feature_names_)}

    def cost_info(self) -> dict[str, float | int | None]:
        """Size and prediction cost of the oblivious trees.

        A tree of depth ``d`` has ``d`` split conditions (one per level) and ``2^d`` leaves; a
        prediction evaluates ``d`` comparisons and one addition per tree.

        Returns:
            ``n_parameters`` (splits + leaf values) and ``flops_per_sample``.
        """
        depth = int(self.model_.get_all_params()["depth"])
        trees = int(self.model_.tree_count_)
        return {
            "n_parameters": trees * (depth + 2**depth),
            "flops_per_sample": trees * (depth + 1),
        }
