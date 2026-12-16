"""A validation ensemble of the 36-hour single LSTM and balanced hourly MoE."""

import os
from pathlib import Path
from typing import Any, Self

import numpy as np

from leafwet.data.bundle import DataBundle
from leafwet.models.base import BaseModel
from leafwet.models.dhruv_lstm import LSTMModel
from leafwet.models.registry import register
from leafwet.utils.seeding import seed_everything


@register("dhruv_lstm_blend")
class LSTMBlend(BaseModel):
    """Average a climate-balanced MoE and the 36-hour single-LSTM predictions."""

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Fit both components with separate checkpoints and reproducible seeds."""
        blend_keys = {"moe_weight"}
        params = {key: value for key, value in self.params.items() if key not in blend_keys}
        engineered_context = bool(self.flags.get("engineered_context", True))
        geography_flags = {
            key: bool(self.flags.get(key, False))
            for key in ("climate_region_feature", "coast_distance_feature")
        }
        self.moe_ = LSTMModel(
            params,
            {
                "engineered_context": engineered_context,
                **geography_flags,
                "use_moe": True,
                "per_hour_router": True,
                "climate_balanced_objective": True,
            },
            self.seed,
        )
        self.single_ = LSTMModel(
            params,
            {
                "engineered_context": engineered_context,
                **geography_flags,
                "use_moe": False,
                "per_hour_router": False,
                "climate_balanced_objective": False,
            },
            self.seed,
        )

        root = Path(work_dir) if work_dir is not None else None
        seed_everything(self.seed)
        self.moe_.fit(train, valid, work_dir=root / "moe" if root is not None else None)
        seed_everything(self.seed)
        self.single_.fit(
            train, valid, work_dir=root / "single" if root is not None else None
        )
        self.moe_weight_ = float(self.params.get("moe_weight", 0.5))
        if not 0.0 <= self.moe_weight_ <= 1.0:
            raise ValueError("moe_weight must be between 0 and 1")
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Return a fixed weighted average of the two component predictions."""
        moe_prediction = self.moe_.predict(bundle)
        single_prediction = self.single_.predict(bundle)
        return self.moe_weight_ * moe_prediction + (1.0 - self.moe_weight_) * single_prediction

    def fit_info(self) -> dict[str, Any]:
        """Report component epochs and the MoE's validation routing diagnostics."""
        info: dict[str, Any] = {
            "blend_moe_weight": self.moe_weight_,
            "moe_epochs": self.moe_.epochs_run_,
            "single_epochs": self.single_.epochs_run_,
            "moe_best_epoch": self.moe_.best_epoch_,
            "single_best_epoch": self.single_.best_epoch_,
        }
        info.update({f"moe_{key}": value for key, value in self.moe_.fit_info().items()})
        return info

    def cost_info(self) -> dict[str, float | int | None]:
        """Sum the parameters and inference work of the two fitted components."""
        moe_cost = self.moe_.cost_info()
        single_cost = self.single_.cost_info()
        return {
            "n_parameters": int(moe_cost["n_parameters"] or 0)
            + int(single_cost["n_parameters"] or 0),
            "flops_per_sample": float(moe_cost["flops_per_sample"] or 0.0)
            + float(single_cost["flops_per_sample"] or 0.0),
        }
