"""Tests of the model registry (one model per module, imported on demand)."""

import os
import subprocess
import sys

import numpy as np
import pytest

from leafwet.data.bundle import DataBundle
from leafwet.models.base import BaseModel
from leafwet.models.registry import available_models, get_model_class, register


class _Constant(BaseModel):
    """Tiny model used to test registration."""

    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> "_Constant":
        """Do nothing.

        Args:
            train: Unused.
            valid: Unused.
            work_dir: Unused.

        Returns:
            The model.
        """
        return self

    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict zero hours.

        Args:
            bundle: Days to predict.

        Returns:
            Zeros.
        """
        return np.zeros(len(bundle.daily))


def test_baselines_are_listed_without_importing_them() -> None:
    """Model modules are listed by file name."""
    assert {"baseline_median", "baseline_lightgbm"} <= set(available_models())


def test_get_model_class_imports_the_module() -> None:
    """The requested model is imported and registered under its module name."""
    cls = get_model_class("baseline_median")
    assert issubclass(cls, BaseModel) and cls.name == "baseline_median"


def test_unknown_model_raises_with_the_available_names() -> None:
    """An unknown name lists the available models."""
    with pytest.raises(KeyError, match="baseline_median"):
        get_model_class("does_not_exist")


def test_name_must_match_module_inside_the_package() -> None:
    """A model of leafwet.models must be registered under its module name."""
    misplaced = type("Misplaced", (_Constant,), {"__module__": "leafwet.models.abdel_ridge"})
    with pytest.raises(ValueError, match="must live in"):
        register("abdel_other")(misplaced)


def test_duplicate_name_and_wrong_type_raise() -> None:
    """A taken name or a non-model class is refused."""
    register("test_constant")(_Constant)
    other = type("Other", (_Constant,), {"__module__": __name__})
    with pytest.raises(ValueError, match="already registered"):
        register("test_constant")(other)
    with pytest.raises(TypeError):
        register("not_a_model")(dict)  # type: ignore[arg-type]


def test_gbdt_runs_never_load_pytorch() -> None:
    """Training code for GBDT does not import PyTorch (macOS OpenMP clash, DEC-026)."""
    code = (
        "import sys\n"
        "from leafwet.training.runner import train_experiment\n"
        "from leafwet.models.registry import get_model_class\n"
        "from leafwet.utils.seeding import seed_everything\n"
        "from leafwet.registry.run import begin_run\n"
        "get_model_class('baseline_lightgbm'); seed_everything(0)\n"
        "print('torch' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
