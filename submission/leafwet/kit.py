"""Final hand-in model of the code kit (Phase 5, DEC-064), shared by ``submission/model.py``.

The kit trains, inside ``fit``, the members of the selected ensemble exactly as ``lw predict``
does for the Kaggle file: each completed seed run of the chosen experiments, with its saved
configuration and the CV median training length, on every training station under the common
contract (cleaning, sensor-failure flags hidden, regime indicator). ``predict`` averages each
member's seeds, combines the members with the ensemble weights and applies the monotone median
map.

The ensemble weights and the median map are **hyperparameters selected by cross-validation on the
training data** (like the number of boosting rounds): they are read from the generated
specification file ``final_config.json`` (``scripts/build_submission.py``), never edited by hand.

Original contributions (boolean constructor parameters of the kit, True by default, switched off
one at a time by the organisers' ablation):

* ``hourly_sequence_model``: the hourly members (GRU, and the TCN when the ensemble has one).
  Off: LightGBM only (its own median map).
* ``physics_features``: the physics feature blocks of LightGBM (hourly-derived physics, aligned
  night windows, extra physics), the physics channels of the GRU (dew-point depression,
  vapour-pressure deficit) and of the TCN (hourly physics and engineered daily features). Off:
  raw inputs, site, calendar, lags and smoothing only.
* ``median_map``: the monotone median map applied to the combined prediction. Off: raw ensemble
  (also when the specification has no map).
* ``attention_model``: the Temporal Fusion Transformer member. Off: the ensemble without it.
* ``recurrent_model``: the TCN-BiGRU member. Off: the ensemble without it.

When a member is off, the weights of the others are rescaled to sum to 1.

The competition folders are read by :func:`read_folder_bundle`, an unguarded reader used only
here (DEC-019): the harness keeps its guarded training loader.

Every run is seeded after its model module (and PyTorch) is imported, with PyTorch's
deterministic kernels, so that repeated fits of the kit (the organisers' full run and its ablation
runs) are identical on CUDA; Apple's MPS backend has no deterministic mode.

The LightGBM member runs in a **separate process** (``spawn``): it reads the folder, prepares the
data, trains or predicts there, and the main process only keeps its pickled models. On macOS the
LightGBM and PyTorch wheels each carry an OpenMP runtime, and one process using both aborts or
deadlocks whatever the import order (checked, DEC-064); the isolation is harmless on Linux.
"""

import json
import multiprocessing
import os
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd

from leafwet.config import DataOptions, from_dict, load_data_config
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_SUBDIR,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOURLY_SUBDIR,
    STATION_COLUMN,
)
from leafwet.data.loaders import read_daily_file, read_hourly_file, read_stations
from leafwet.data.prepare import (
    days_in,
    mask_targets,
    prepare_inputs,
    prepare_training,
    strip_targets,
)
from leafwet.evaluation.postprocess import MedianMap
from leafwet.models.base import BaseModel
from leafwet.models.registry import get_model_class
from leafwet.utils.seeding import seed_everything

SPEC_FILE = "final_config.json"
"""Name of the generated specification file in the hand-in folder."""

SEQUENCE_MEMBER = "gru"
"""Member name of the hourly sequence model."""

TCN_MEMBER = "tcn"
"""Member name of the hourly temporal convolutional network (DEC-065)."""

TFT_MEMBER = "tft"
"""Member name of the Temporal Fusion Transformer."""

HYBRID_MEMBER = "tcn_bigru"
"""Member name of the TCN followed by a bidirectional GRU."""

TCN_FAMILY = (TCN_MEMBER, TFT_MEMBER, HYBRID_MEMBER)
"""Members sharing the TCN's inputs, hence its physics switches."""

HOURLY_MEMBERS = (SEQUENCE_MEMBER, *TCN_FAMILY)
"""Members switched off together by ``hourly_sequence_model``."""

GBDT_MEMBER = "lgbm"
"""Member name of the daily gradient-boosting model."""

ENSEMBLE_MAP = "ensemble"
"""Median map of the full ensemble."""

GBDT_ONLY_MAP = "lgbm_only"
"""Median map of LightGBM alone (``hourly_sequence_model`` off)."""

PHYSICS_OFF_FEATURES = {"physics": False, "night_windows": "none", "extra_physics": False}

PHYSICS_OFF_TCN_FLAGS = {"hourly_physics": False, "engineered_context": False}
"""TCN switches without the physics contribution (hourly physics channels and their differences,
engineered daily physics features)."""
"""Feature options of LightGBM without the physics contribution."""

MIN_DH = 0.0
"""Smallest possible daily wetness duration (hours)."""

MAX_DH = 24.0
"""Largest possible daily wetness duration (hours)."""

OUTPUT_DATE_FORMAT = "%Y-%m-%d"
"""Date format of the predictions."""


@dataclass(frozen=True)
class MemberRun:
    """One seed run of an ensemble member, as trained by ``fit``.

    Attributes:
        model: Registered model name.
        seed: Seed of the run.
        params: Model parameters (training length already set to the CV median).
        data: Data options (``DataOptions`` fields).
        source: Run folder it comes from (provenance only).
    """

    model: str
    seed: int
    params: dict[str, Any]
    data: dict[str, Any]
    source: str = ""
    flags: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class KitSpec:
    """Generated specification of the hand-in model.

    Attributes:
        members: Member name → its seed runs.
        weights: Member name → ensemble weight (non-negative, summing to 1).
        maps: Map name → ``{"centres": [...], "values": [...]}``.
        provenance: Free-form origin of every value (experiments, commit, date).
    """

    members: dict[str, list[MemberRun]]
    weights: dict[str, float]
    maps: dict[str, dict[str, list[float]]]
    provenance: dict[str, Any] = field(default_factory=dict)


def write_kit_spec(spec: KitSpec, path: str | os.PathLike[str]) -> Path:
    """Write a specification as indented JSON.

    Args:
        spec: Specification.
        path: Destination file.

    Returns:
        The written path.
    """
    target = Path(path)
    target.write_text(json.dumps(asdict(spec), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def load_kit_spec(path: str | os.PathLike[str]) -> KitSpec:
    """Read a specification written by :func:`write_kit_spec`.

    Args:
        path: Specification file.

    Returns:
        The specification.

    Raises:
        ValueError: If a member has no run or no weight.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    members = {name: [MemberRun(**run) for run in runs] for name, runs in raw["members"].items()}
    for name, runs in members.items():
        if not runs or name not in raw["weights"]:
            raise ValueError(f"member {name!r} needs at least one run and a weight")
    return KitSpec(members, raw["weights"], raw["maps"], raw.get("provenance", {}))


def read_folder_bundle(folder: str | os.PathLike[str]) -> DataBundle:
    """Read a competition-format folder (``stations.csv``, ``daily/``, ``hourly/``).

    Unguarded on purpose (DEC-019): used only by the code kit, on the folders the organisers
    pass to ``fit`` and ``predict``.

    Args:
        folder: Training or test folder.

    Returns:
        The bundle, sorted by station and day (and hour).
    """
    root = Path(folder)
    daily_files = sorted((root / DAILY_SUBDIR).glob("*.csv"))
    hourly_files = sorted((root / HOURLY_SUBDIR).glob("*.csv"))
    daily = pd.concat([read_daily_file(f) for f in daily_files], ignore_index=True)
    hourly = pd.concat([read_hourly_file(f) for f in hourly_files], ignore_index=True)
    daily = daily.sort_values([STATION_COLUMN, DATE_COLUMN], ignore_index=True)
    hourly = hourly.sort_values([STATION_COLUMN, DATE_COLUMN, HOUR_COLUMN], ignore_index=True)
    return DataBundle(daily, hourly, read_stations(root))


def _data_key(run: MemberRun) -> str:
    """Key of a run's data options (runs sharing them share one prepared bundle).

    Args:
        run: Member run.

    Returns:
        Canonical JSON of the data options.
    """
    return json.dumps(run.data, sort_keys=True)


CUBLAS_WORKSPACE = ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
"""cuBLAS setting needed by PyTorch's deterministic algorithms on CUDA (set before CUDA starts)."""

os.environ.setdefault(*CUBLAS_WORKSPACE)

ISOLATED_MEMBERS = (GBDT_MEMBER,)
"""Members trained and applied in a child process (OpenMP isolation from PyTorch)."""


def _in_child_process(function: Any, *args: Any) -> Any:
    """Run a module-level function in a fresh ``spawn`` process and return its result.

    Args:
        function: Picklable module-level function.
        *args: Its picklable arguments.

    Returns:
        The function's return value.
    """
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(function, args)


def _prepared_training(raw: DataBundle, runs: list[MemberRun]) -> dict[str, DataBundle]:
    """Training bundles of the runs' data options (flags hidden, regime applied).

    Args:
        raw: Raw training bundle.
        runs: Member runs.

    Returns:
        Data-options key → masked training bundle.
    """
    config = load_data_config()
    prepared = {}
    for run in runs:
        key = _data_key(run)
        if key not in prepared:
            data = prepare_training(raw, config, from_dict(DataOptions, run.data))
            prepared[key] = mask_targets(data.bundle, days_in(data.bundle.daily, data.hidden))
    return prepared


def _prepared_test(raw: DataBundle, runs: list[MemberRun]) -> dict[str, DataBundle]:
    """Test bundles of the runs' data options (cleaned inputs, targets stripped).

    Args:
        raw: Raw test bundle.
        runs: Member runs.

    Returns:
        Data-options key → test bundle.
    """
    config = load_data_config()
    return {
        _data_key(run): strip_targets(prepare_inputs(raw, config, from_dict(DataOptions, run.data)))
        for run in runs
    }


def fit_member(
    member: str, runs: list[MemberRun], train_dir: str | os.PathLike[str], physics: bool
) -> list[BaseModel]:
    """Train every seed run of a member on a training folder.

    Args:
        member: Member name.
        runs: Its seed runs.
        train_dir: Competition-format training folder.
        physics: Whether the physics contribution is on.

    Returns:
        The fitted models, in run order.
    """
    prepared = _prepared_training(read_folder_bundle(train_dir), runs)
    models = []
    for run in runs:
        # Import the model module (and PyTorch) before seeding, so the first run is seeded too;
        # deterministic kernels make repeated fits identical on CUDA (the organisers' T4).
        model_class = get_model_class(run.model)
        seed_everything(run.seed, deterministic=True)
        params = member_params(member, run.params, physics)
        model = model_class(params, member_flags(member, run.flags, physics), run.seed)
        model.fit(prepared[_data_key(run)], None, work_dir=None)
        models.append(model)
    return models


def predict_member(
    runs: list[MemberRun], models: list[BaseModel], test_dir: str | os.PathLike[str]
) -> np.ndarray:
    """Mean prediction of a member's seeds on a test folder.

    Args:
        runs: The member's seed runs.
        models: Their fitted models.
        test_dir: Competition-format test folder.

    Returns:
        Predictions aligned with the folder's daily rows, clipped to [0, 24].
    """
    tests = _prepared_test(read_folder_bundle(test_dir), runs)
    values = [
        np.asarray(model.predict(tests[_data_key(run)]), dtype=float)
        for run, model in zip(runs, models, strict=True)
    ]
    return np.clip(np.mean(values, axis=0), MIN_DH, MAX_DH)


def fit_member_pickled(
    member: str, runs: list[MemberRun], train_dir: str | os.PathLike[str], physics: bool
) -> bytes:
    """:func:`fit_member`, returning the pickled models (child-process entry point).

    Args:
        member: Member name.
        runs: Its seed runs.
        train_dir: Training folder.
        physics: Whether the physics contribution is on.

    Returns:
        The pickled list of fitted models.
    """
    return pickle.dumps(fit_member(member, runs, train_dir, physics))


def predict_member_pickled(
    runs: list[MemberRun], models: bytes, test_dir: str | os.PathLike[str]
) -> np.ndarray:
    """:func:`predict_member` on pickled models (child-process entry point).

    Args:
        runs: The member's seed runs.
        models: Pickled models from :func:`fit_member_pickled`.
        test_dir: Test folder.

    Returns:
        The member's mean predictions.
    """
    return predict_member(runs, pickle.loads(models), test_dir)  # noqa: S301 (own file)


def member_flags(member: str, flags: dict[str, Any], physics: bool) -> dict[str, Any]:
    """Model flags of a member run with the physics contribution on or off.

    Args:
        member: Member name.
        flags: Saved flags of the run.
        physics: Whether the physics contribution is on.

    Returns:
        A copy of the flags, with the physics switches of the TCN family off when ``physics`` is
        False.
    """
    adjusted = dict(flags)
    if not physics and member in TCN_FAMILY:
        adjusted.update(PHYSICS_OFF_TCN_FLAGS)
    return adjusted


def member_params(member: str, params: dict[str, Any], physics: bool) -> dict[str, Any]:
    """Parameters of a member run with the physics contribution on or off.

    Args:
        member: Member name.
        params: Saved parameters of the run.
        physics: Whether the physics contribution is on.

    Returns:
        A copy of the parameters, with the physics blocks or channels removed when off.
    """
    adjusted = json.loads(json.dumps(params))
    if physics:
        return adjusted
    if member == GBDT_MEMBER:
        adjusted["features"] = {**adjusted.get("features", {}), **PHYSICS_OFF_FEATURES}
    elif member == SEQUENCE_MEMBER:
        adjusted["physics_channels"] = False
    return adjusted


class KitModel:
    """Ensemble of the selected members with the switchable contributions."""

    def __init__(
        self,
        spec: KitSpec,
        hourly_sequence_model: bool = True,
        physics_features: bool = True,
        median_map: bool = True,
        attention_model: bool = True,
        recurrent_model: bool = True,
    ) -> None:
        """Store the specification and the contribution switches.

        Args:
            spec: Generated specification.
            hourly_sequence_model: Keep the hourly members.
            physics_features: Keep the physics features and channels.
            median_map: Apply the median map, when the specification has one.
            attention_model: Keep the Temporal Fusion Transformer member.
            recurrent_model: Keep the TCN-BiGRU member.
        """
        self.spec = spec
        self.hourly_sequence_model = hourly_sequence_model
        self.physics_features = physics_features
        self.median_map = median_map
        self.attention_model = attention_model
        self.recurrent_model = recurrent_model

    def active_members(self) -> list[str]:
        """Members trained and combined under the current switches.

        Returns:
            Member names, in specification order.

        Raises:
            ValueError: If the switches leave no member.
        """
        off = set() if self.hourly_sequence_model else set(HOURLY_MEMBERS)
        if not self.attention_model:
            off.add(TFT_MEMBER)
        if not self.recurrent_model:
            off.add(HYBRID_MEMBER)
        active = [name for name in self.spec.members if name not in off]
        if not active:
            raise ValueError("the contribution switches leave no ensemble member")
        return active

    def fit(self, train_dir: str | os.PathLike[str]) -> Self:
        """Train every seed run of every active member on the training folder.

        Args:
            train_dir: Competition-format training folder.

        Returns:
            The fitted model.
        """
        self.models_: dict[str, list[BaseModel] | bytes] = {}
        for member in self.active_members():
            runs = self.spec.members[member]
            if member in ISOLATED_MEMBERS:
                self.models_[member] = _in_child_process(
                    fit_member_pickled, member, runs, str(train_dir), self.physics_features
                )
            else:
                self.models_[member] = fit_member(member, runs, train_dir, self.physics_features)
        return self

    def _member_prediction(self, member: str, test_dir: str | os.PathLike[str]) -> np.ndarray:
        """Mean prediction of a member's seeds (in a child process for isolated members).

        Args:
            member: Member name.
            test_dir: Test folder.

        Returns:
            Predictions aligned with the folder's daily rows.
        """
        runs, models = self.spec.members[member], self.models_[member]
        if member in ISOLATED_MEMBERS:
            return _in_child_process(predict_member_pickled, runs, models, str(test_dir))
        return predict_member(runs, models, test_dir)

    def predict(self, test_dir: str | os.PathLike[str]) -> pd.DataFrame:
        """Predict every station-day of a competition-format test folder.

        Args:
            test_dir: Test folder (its targets are empty and never read).

        Returns:
            ``station_id``, ``date`` (``YYYY-MM-DD``) and ``dh`` in [0, 24], one row per row of
            ``test_dir/daily``.
        """
        raw = read_folder_bundle(test_dir)
        members = self.active_members()
        weights = np.array([self.spec.weights[m] for m in members], dtype=float)
        weights = weights / weights.sum()
        combined = sum(
            w * self._member_prediction(m, test_dir) for w, m in zip(weights, members, strict=True)
        )
        if self.median_map and self.spec.maps:
            hourly = any(member in HOURLY_MEMBERS for member in self.active_members())
            name = ENSEMBLE_MAP if hourly else GBDT_ONLY_MAP
            points = self.spec.maps[name]
            centres = np.asarray(points["centres"], dtype=float)
            combined = MedianMap(centres, np.asarray(points["values"], dtype=float)).apply(combined)
        return pd.DataFrame(
            {
                STATION_COLUMN: raw.daily[STATION_COLUMN].astype(str).to_numpy(),
                DATE_COLUMN: raw.daily[DATE_COLUMN].dt.strftime(OUTPUT_DATE_FORMAT).to_numpy(),
                "dh": np.clip(combined, MIN_DH, MAX_DH),
            }
        )
