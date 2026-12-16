"""Blend the strongest existing LSTM ensemble with a zero-inflated duration model."""

import os
from pathlib import Path
from typing import Any, Self

import numpy as np

from leafwet.data.bundle import DataBundle
from leafwet.models.base import BaseModel
from leafwet.models.dhruv_lstm_blend import LSTMBlend
from leafwet.models.dhruv_zero_inflated import ZeroInflatedLSTM
from leafwet.models.registry import register
from leafwet.utils.seeding import seed_everything


@register("dhruv_hurdle_blend")
class HurdleBlend(BaseModel):
    """Average the MoE/single-LSTM blend with a zero-inflated daily model.

    The fixed mixture weight is specified before validation (no tuning on the scored fold):
    the existing LSTM blend receives most of the weight, while the hurdle model contributes
    information about whether a day is dry and its duration conditional on being wet.
    """

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Fit both component models with independent checkpoints."""
        self.hurdle_weight_ = float(self.params.get("hurdle_weight", 0.25))
        if not 0.0 <= self.hurdle_weight_ <= 1.0:
            raise ValueError("hurdle_weight must be between 0 and 1")

        engineered_context = bool(self.flags.get("engineered_context", True))
        geography_flags = {
            key: bool(self.flags.get(key, False))
            for key in ("climate_region_feature", "coast_distance_feature")
        }
        root = Path(work_dir) if work_dir is not None else None
        component_params = {
            key: value for key, value in self.params.items() if key != "hurdle_weight"
        }

        seed_everything(self.seed)
        self.base_ = LSTMBlend(
            component_params,
            {"engineered_context": engineered_context, **geography_flags},
            self.seed,
        )
        self.base_.fit(
            train,
            valid,
            work_dir=root / "base" if root is not None else None,
        )

        seed_everything(self.seed)
        self.hurdle_ = ZeroInflatedLSTM(
            component_params,
            {
                "engineered_context": engineered_context,
                **geography_flags,
                "climate_balanced_objective": bool(
                    self.flags.get("climate_balanced_hurdle", False)
                ),
            },
            self.seed,
        )
        self.hurdle_.fit(
            train,
            valid,
            work_dir=root / "hurdle" if root is not None else None,
        )
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Return the fixed weighted average of the base and hurdle predictions."""
        base_prediction = self.base_.predict(bundle)
        hurdle_prediction = self.hurdle_.predict(bundle)
        prediction = (
            (1.0 - self.hurdle_weight_) * base_prediction
            + self.hurdle_weight_ * hurdle_prediction
        )
        return prediction.clip(0.0, 24.0)

    def fit_info(self) -> dict[str, Any]:
        """Expose component training details in the normal run metadata."""
        info: dict[str, Any] = {
            "hurdle_weight": self.hurdle_weight_,
            "hurdle_climate_balanced": bool(
                self.flags.get("climate_balanced_hurdle", False)
            ),
            "base_best_epoch": self.base_.fit_info().get("moe_best_epoch"),
            "hurdle_best_epoch": self.hurdle_.fit_info().get("best_epoch"),
            "hurdle_probability_threshold": self.hurdle_.wet_threshold_,
        }
        return info

    def cost_info(self) -> dict[str, float | int | None]:
        """Sum model size and inference cost of the two components."""
        base = self.base_.cost_info()
        hurdle = self.hurdle_.cost_info()
        return {
            "n_parameters": int(base["n_parameters"] or 0)
            + int(hurdle["n_parameters"] or 0),
            "flops_per_sample": float(base["flops_per_sample"] or 0.0)
            + float(hurdle["flops_per_sample"] or 0.0),
        }
