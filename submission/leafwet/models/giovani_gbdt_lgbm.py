"""Family B: daily LightGBM on our feature engineering (Giovani's track, DEC-046/047/054).

Features: :func:`~leafwet.data.build.build_features` with ``params.features``
(:class:`~leafwet.data.build.FeatureOptions`). Loss and sample weights are hyperparameters
(``params.loss``, ``params.huber_delta``, ``params.weights``, ``params.outside_weight``,
:mod:`leafwet.training.objectives`). Early stopping on the validation bundle, whose targets the
runner keeps on the main subset only (DEC-052), always on the climate-balanced MAE whatever the
loss (DEC-055); the final model trains ``num_boost_round`` trees
(the runner records the median best iteration, DEC-025). Missing predictions (none expected:
LightGBM handles NaN inputs) are filled by the month × climate median fallback.

Every other key of ``params`` is passed to LightGBM (``learning_rate``, ``num_leaves``…).
"""

import os
from typing import Any, Self

import lightgbm as lgb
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
    lightgbm_objective,
    sample_weights,
    validation_weights,
)
from leafwet.utils.threads import default_num_threads

LOOP_KEYS = frozenset({"num_boost_round", "early_stopping_rounds", "features"}) | LOSS_KEYS
"""Parameters consumed by this module, not passed to LightGBM."""

DEFAULT_ROUNDS = 3000
"""Maximum number of trees when ``num_boost_round`` is absent."""

EARLY_STOPPING_METRIC = "l1"
"""Validation metric of early stopping (the MAE, whatever the training loss; DEC-055)."""


def _depth(node: dict[str, Any]) -> int:
    """Depth of the deepest leaf under a node of a dumped LightGBM tree.

    Args:
        node: Node of ``dump_model()["tree_info"][i]["tree_structure"]``.

    Returns:
        Number of splits on the longest root-to-leaf path (0 for a single leaf).
    """
    if "left_child" not in node:
        return 0
    return 1 + max(_depth(node["left_child"]), _depth(node["right_child"]))


@register("giovani_gbdt_lgbm")
class GBDTLightGBM(BaseModel):
    """Daily LightGBM with configurable features, loss and sample weights."""

    def _lgb_params(self) -> dict[str, Any]:
        """LightGBM parameters with the objective, the seed and reproducibility settings.

        Returns:
            Parameters for ``lightgbm.train``.
        """
        params = {key: value for key, value in self.params.items() if key not in LOOP_KEYS}
        params.update(lightgbm_objective(self.params))
        params["metric"] = EARLY_STOPPING_METRIC
        params.update(seed=self.seed, deterministic=True, force_col_wise=True, verbosity=-1)
        params.setdefault("num_threads", default_num_threads())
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
        train_set = lgb.Dataset(
            features[known], train.daily[DAILY_TARGET].to_numpy()[known], weight=weights
        )
        callbacks, valid_sets = [], []
        if valid is not None and self.params.get("early_stopping_rounds"):
            valid_known = valid.daily[DAILY_TARGET].notna().to_numpy()
            valid_features = self._features(valid)[valid_known]
            valid_target = valid.daily[DAILY_TARGET].to_numpy()[valid_known]
            valid_weights = validation_weights(
                valid.daily[STATION_COLUMN].to_numpy()[valid_known], load_station_groups()
            )
            valid_sets = [
                lgb.Dataset(valid_features, valid_target, weight=valid_weights, reference=train_set)
            ]
            stopping = int(self.params["early_stopping_rounds"])
            callbacks = [lgb.early_stopping(stopping, verbose=False)]
        rounds = int(self.params.get("num_boost_round", DEFAULT_ROUNDS))
        self.booster_ = lgb.train(
            self._lgb_params(), train_set, rounds, valid_sets=valid_sets, callbacks=callbacks
        )
        best = self.booster_.best_iteration
        self.best_iteration_ = int(best) if best and best > 0 else self.booster_.num_trees()
        self.fallback_ = MonthClimateMedian(prediction_groups()).fit(train.daily)
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict with the best iteration; fill any gap with the fallback.

        Args:
            bundle: Days to predict.

        Returns:
            Predictions aligned with ``bundle.daily``.
        """
        raw = self.booster_.predict(self._features(bundle), num_iteration=self.best_iteration_)
        return self.fallback_.fill(raw, bundle.daily.reset_index(drop=True))

    def fit_info(self) -> dict[str, Any]:
        """Report the best iteration (its median across folds feeds the final model).

        Returns:
            ``{"best_iteration": n, "n_features": k}``.
        """
        return {"best_iteration": self.best_iteration_, "n_features": len(self.feature_names_)}

    def cost_info(self) -> dict[str, float | int | None]:
        """Size and prediction cost of the trees used (up to the best iteration).

        ``n_parameters`` counts tree nodes (splits and leaves); ``flops_per_sample`` is an upper
        bound: one comparison per level of the deepest path of each tree plus one addition per
        tree.

        Returns:
            ``n_parameters`` and ``flops_per_sample``.
        """
        trees = self.booster_.dump_model(num_iteration=self.best_iteration_)["tree_info"]
        nodes = sum(2 * tree["num_leaves"] - 1 for tree in trees)
        operations = sum(_depth(tree["tree_structure"]) + 1 for tree in trees)
        return {"n_parameters": int(nodes), "flops_per_sample": int(operations)}
