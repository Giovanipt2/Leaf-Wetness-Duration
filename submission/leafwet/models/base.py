"""Common interface of every harness model (DEC-014).

A model receives :class:`~leafwet.data.bundle.DataBundle` objects (daily, hourly and station
frames already guarded and split by the common folds) and predicts one value per row of
``bundle.daily``. The runner takes care of folds, seeds, clipping to [0, 24], out-of-fold files
and metrics, so a model only implements :meth:`BaseModel.fit` and :meth:`BaseModel.predict`.

Example:
    A new model in ``src/leafwet/models/<member>_<model>.py``::

        @register("abdel_ridge")
        class Ridge(BaseModel):
            def fit(self, train, valid=None, work_dir=None):
                ...
                return self

            def predict(self, bundle):
                return np.full(len(bundle.daily), 8.0)
"""

import os
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np

from leafwet.data.bundle import DataBundle
from leafwet.utils.io import atomic_path


class BaseModel(ABC):
    """Base class of the harness models.

    Attributes:
        name: Registered name, set by :func:`~leafwet.models.registry.register`.
        params: Hyperparameters from ``configs/models/<name>.yaml`` (after overrides).
        flags: Boolean switches of candidate contributions.
        seed: Seed of the run; use it for every random choice of the model.
    """

    name: ClassVar[str] = ""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        flags: dict[str, bool] | None = None,
        seed: int = 0,
    ) -> None:
        """Store the configuration.

        Args:
            params: Hyperparameters.
            flags: Contribution switches.
            seed: Seed of the run.
        """
        self.params = dict(params or {})
        self.flags = dict(flags or {})
        self.seed = seed

    @abstractmethod
    def fit(
        self,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: str | os.PathLike[str] | None = None,
    ) -> Self:
        """Learn from the training bundle.

        Everything learned (normalisation, imputation, thresholds) must come from ``train``.
        ``valid`` may be used for early stopping only (DEC-025).

        Args:
            train: Training stations of the fold.
            valid: Validation stations of the fold (None when training the final model).
            work_dir: Folder for checkpoints of this fold (networks); None if not needed.

        Returns:
            The fitted model.
        """

    @abstractmethod
    def predict(self, bundle: DataBundle) -> np.ndarray:
        """Predict the daily leaf wetness duration.

        Args:
            bundle: Stations and days to predict.

        Returns:
            One prediction (hours) per row of ``bundle.daily``, in the same order. Values are
            clipped to [0, 24] by the runner; NaN is not allowed.
        """

    def fit_info(self) -> dict[str, Any]:
        """Facts about the last fit, stored in the run history (e.g. ``best_iteration``).

        Keys starting with ``best_`` are summarised by their median across folds, which the
        final model uses (DEC-025).

        Returns:
            JSON-serialisable dictionary; empty by default.
        """
        return {}

    def cost_info(self) -> dict[str, float | int | None]:
        """Size and compute cost of the fitted model, for the cost analysis (DEC-029).

        Times and serialised size are measured by the runner for every model; override this
        method to also report:

        * ``n_parameters``: learned scalars (network weights, tree nodes, coefficients);
        * ``flops_per_sample``: floating-point operations to predict one station-day.

        Returns:
            Mapping with any of those keys; missing keys (default) are recorded as unknown.
        """
        return {}

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Save the fitted model with pickle, atomically.

        Args:
            path: Destination file.

        Returns:
            The destination path.
        """
        with atomic_path(path) as tmp_path, tmp_path.open("wb") as handle:
            pickle.dump(self, handle)
        return Path(path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """Load a model saved by :meth:`save` (trusted local files only).

        Args:
            path: Saved model file.

        Returns:
            The model.

        Raises:
            TypeError: If the file does not contain an instance of this class.
        """
        with Path(path).open("rb") as handle:
            model = pickle.load(handle)  # noqa: S301 - files produced by our own runs
        if not isinstance(model, cls):
            raise TypeError(f"{path} contains {type(model).__name__}, not {cls.__name__}")
        return model
