"""Loss functions and sample weights as hyperparameters of every model (D-loss, DEC-035, DEC-054).

``params.loss`` (``"l1"`` default, ``"huber"`` with ``params.huber_delta``, ``"l2"``) is mapped to
each library's objective by :func:`lightgbm_objective` and :func:`catboost_loss`.

``params.weights`` chooses the sample weights, computed in ``fit`` from the training rows with a
known target only, and normalised to mean 1:

* ``"none"``: every day weighs 1;
* ``"station"``: every station weighs the same in total (1 / days of the station);
* ``"sqrt_station"``: in between (1 / √days of the station);
* ``"metric"``: the weight of the ranking metric, 1 / (stations of the climate type × days of the
  station), so every climate type weighs the same (outside stations form their own group).

``params.outside_weight`` multiplies the weight of the stations outside the typology (overseas,
Corsica; 1 keeps them as the scheme says, 0 removes them from the loss).

Early stopping always uses the **MAE**, whatever the training loss (otherwise a Huber or L2 model
would stop at the best Huber or RMSE, not at the best MAE), with :func:`validation_weights`: the
weighted validation MAE then equals the climate-balanced MAE of the validation days (each test
climate type weighs the same, outside stations 0), the ranking metric (DEC-055).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from leafwet.data.climate import OUTSIDE_GROUP
from leafwet.data.constants import STATION_COLUMN

LOSSES = ("l1", "huber", "l2")
"""Accepted values of ``params.loss``."""

WEIGHT_SCHEMES = ("none", "station", "sqrt_station", "metric")
"""Accepted values of ``params.weights``."""

DEFAULT_HUBER_DELTA = 1.0
"""Huber transition point (hours) when ``params.huber_delta`` is absent."""

LOSS_KEYS = frozenset({"loss", "huber_delta", "weights", "outside_weight"})
"""Model parameters consumed here, never passed to a library."""


def _loss(params: Mapping[str, Any]) -> tuple[str, float]:
    """Read and validate the loss of a model.

    Args:
        params: Model parameters.

    Returns:
        ``(loss, huber_delta)``.

    Raises:
        ValueError: If the loss is unknown or the Huber delta is not positive.
    """
    loss = str(params.get("loss", "l1"))
    if loss not in LOSSES:
        raise ValueError(f"params.loss must be one of {LOSSES}, got {loss!r}")
    delta = float(params.get("huber_delta", DEFAULT_HUBER_DELTA))
    if delta <= 0:
        raise ValueError(f"params.huber_delta must be positive, got {delta}")
    return loss, delta


def lightgbm_objective(params: Mapping[str, Any]) -> dict[str, Any]:
    """LightGBM objective of a model's loss.

    Args:
        params: Model parameters.

    Returns:
        ``{"objective": ...}`` (plus ``alpha`` = δ for Huber).
    """
    loss, delta = _loss(params)
    if loss == "huber":
        return {"objective": "huber", "alpha": delta}
    return {"objective": loss}


def catboost_loss(params: Mapping[str, Any]) -> str:
    """CatBoost ``loss_function`` of a model's loss.

    Args:
        params: Model parameters.

    Returns:
        ``"MAE"``, ``"Huber:delta=δ"`` or ``"RMSE"``.
    """
    loss, delta = _loss(params)
    return {"l1": "MAE", "huber": f"Huber:delta={delta}", "l2": "RMSE"}[loss]


def validation_weights(stations: pd.Series, groups: Mapping[str, str]) -> np.ndarray:
    """Weights of the validation rows used by early stopping (climate-balanced MAE).

    With these weights the weighted MAE is the mean over climate types of the mean over their
    stations of the station MAE, i.e. the ranking metric on the validation days; stations outside
    the typology weigh 0, as in the metric.

    Args:
        stations: Station of each validation row with a known target.
        groups: Station → climate group.

    Returns:
        One weight per row, mean 1; uniform if every station is outside the typology.
    """
    try:
        return sample_weights(stations, groups, {"weights": "metric", "outside_weight": 0.0})
    except ValueError:
        return np.ones(len(stations))


def sample_weights(
    stations: pd.Series, groups: Mapping[str, str], params: Mapping[str, Any]
) -> np.ndarray:
    """Sample weights of the training rows (rows with a known target only).

    Args:
        stations: Station of each training row.
        groups: Station → climate group (stations missing here count as outside).
        params: Model parameters (``weights``, ``outside_weight``).

    Returns:
        One weight per row, mean 1.

    Raises:
        ValueError: If the scheme is unknown, ``outside_weight`` is negative, or every weight is
            0.
    """
    scheme = str(params.get("weights", "none"))
    if scheme not in WEIGHT_SCHEMES:
        raise ValueError(f"params.weights must be one of {WEIGHT_SCHEMES}, got {scheme!r}")
    outside_weight = float(params.get("outside_weight", 1.0))
    if outside_weight < 0:
        raise ValueError(f"params.outside_weight must be ≥ 0, got {outside_weight}")
    station = pd.Series(np.asarray(stations), name=STATION_COLUMN)
    group = station.map(lambda s: groups.get(s, OUTSIDE_GROUP))
    days = station.map(station.value_counts())
    if scheme == "none":
        weights = np.ones(len(station))
    elif scheme == "station":
        weights = 1.0 / days.to_numpy(dtype=float)
    elif scheme == "sqrt_station":
        weights = 1.0 / np.sqrt(days.to_numpy(dtype=float))
    else:
        stations_per_group = station.groupby(group).transform("nunique")
        weights = 1.0 / (stations_per_group.to_numpy(dtype=float) * days.to_numpy(dtype=float))
    weights = np.where(group.to_numpy() == OUTSIDE_GROUP, weights * outside_weight, weights)
    total = weights.sum()
    if total <= 0:
        raise ValueError(
            "every sample weight is 0 (outside_weight = 0 with outside stations only?)"
        )
    return weights * len(weights) / total
