"""Baseline B: LightGBM (L1 objective) on the raw daily inputs and station descriptors.

Inputs: every numeric daily column plus latitude, longitude and altitude
(:func:`~leafwet.data.features.daily_features`). Missing inputs are handled natively. With a
validation bundle it uses early stopping on it and predicts with the best iteration (DEC-025);
without one (final model) it trains ``num_boost_round`` trees. Template for GBDT models.
"""

import os
from typing import Any, Self

import lightgbm as lgb
import numpy as np

from leafwet.data.bundle import DataBundle
from leafwet.data.constants import DAILY_TARGET
from leafwet.data.features import daily_features
from leafwet.models.base import BaseModel
from leafwet.models.registry import register
from leafwet.utils.threads import default_num_threads


@register("baseline_lightgbm")
class LightGBMModel(BaseModel):
    """LightGBM on raw daily columns with native early stopping.

    ``params`` keys: ``num_boost_round`` and ``early_stopping_rounds`` (loop settings); every
    other key is passed to LightGBM (e.g. ``learning_rate``, ``num_leaves``).
    """

    LOOP_KEYS = frozenset({"num_boost_round", "early_stopping_rounds"})
    """Parameters consumed by the training loop, not by LightGBM itself."""

    def _lgb_params(self) -> dict[str, Any]:
        """LightGBM parameters with the seed and reproducibility settings.

        Returns:
            Parameters for ``lightgbm.train``.
        """
        params = {key: value for key, value in self.params.items() if key not in self.LOOP_KEYS}
        params.update(seed=self.seed, deterministic=True, force_col_wise=True, verbosity=-1)
        params.setdefault("num_threads", default_num_threads())
        params.setdefault("objective", "l1")
        return params

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Train, with early stopping on ``valid`` when given.

        Args:
            train: Training bundle.
            valid: Validation bundle for early stopping (None for the final model).
            work_dir: Unused.

        Returns:
            The fitted model.
        """
        known = train.daily[DAILY_TARGET].notna().to_numpy()
        features = daily_features(train)
        self.feature_names_ = list(features.columns)
        train_set = lgb.Dataset(features[known], train.daily[DAILY_TARGET].to_numpy()[known])
        rounds = int(self.params.get("num_boost_round", 1000))
        callbacks, valid_sets = [], []
        if valid is not None and self.params.get("early_stopping_rounds"):
            valid_known = valid.daily[DAILY_TARGET].notna().to_numpy()
            valid_features = daily_features(valid, self.feature_names_)[valid_known]
            valid_target = valid.daily[DAILY_TARGET].to_numpy()[valid_known]
            valid_sets = [lgb.Dataset(valid_features, valid_target, reference=train_set)]
            stopping = int(self.params["early_stopping_rounds"])
            callbacks = [lgb.early_stopping(stopping, verbose=False)]
        self.booster_ = lgb.train(
            self._lgb_params(), train_set, rounds, valid_sets=valid_sets, callbacks=callbacks
        )
        best = self.booster_.best_iteration
        self.best_iteration_ = int(best) if best and best > 0 else self.booster_.num_trees()
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict with the best iteration.

        Args:
            bundle: Days to predict.

        Returns:
            Predictions aligned with ``bundle.daily``.
        """
        features = daily_features(bundle, self.feature_names_)
        return self.booster_.predict(features, num_iteration=self.best_iteration_)

    def fit_info(self) -> dict[str, Any]:
        """Report the best iteration (its median across folds feeds the final model).

        Returns:
            ``{"best_iteration": n}``.
        """
        return {"best_iteration": self.best_iteration_}

    def cost_info(self) -> dict[str, float | int | None]:
        """Size and prediction cost of the trees used (up to the best iteration).

        ``n_parameters`` counts tree nodes (splits and leaves). ``flops_per_sample`` is an upper
        bound: one comparison per level of the deepest path of each tree, plus one addition per
        tree.

        Returns:
            ``n_parameters`` and ``flops_per_sample``.
        """
        trees = self.booster_.dump_model(num_iteration=self.best_iteration_)["tree_info"]
        nodes = sum(2 * tree["num_leaves"] - 1 for tree in trees)
        operations = sum(_depth(tree["tree_structure"]) + 1 for tree in trees)
        return {"n_parameters": int(nodes), "flops_per_sample": int(operations)}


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
