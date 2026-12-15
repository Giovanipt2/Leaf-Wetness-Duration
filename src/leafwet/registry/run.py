"""Run folders, run metadata and run state (start / skip / resume / conflict).

Every training run lives in ``runs/<experiment>/<model>/seed_<k>/``::

    config.yaml      model configuration actually used
    meta.json        identity (hashes), status, timings, flags, git and machine info
    history.csv      one row per epoch (networks) or per fold (other models)
    train.log        log lines of the run
    checkpoints/     last.pt / best.pt (networks only; git-ignored)
    oof/             out-of-fold predictions (git-ignored)
    eval/            metrics computed from oof/ (committed)

A run is identified by :attr:`RunSpec.run_hash`, built from the model configuration, the seed,
the validation view and the hashes of the data configuration and of the folds (DEC-016). Before
training, :func:`decide_action` compares the folder with the spec:

* ``start``: no run yet;
* ``skip``: a completed run with the same hash exists (completed runs are never touched);
* ``resume``: an unfinished run (interrupted or failed) with the same hash exists;
* ``conflict``: the folder holds a run with another hash; nothing is overwritten.

Re-running a command is therefore always safe, and ``dry_run`` shows the decision only.
"""

import csv
import hashlib
import io
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from leafwet.config import ModelConfig, config_hash, config_to_dict, save_config
from leafwet.utils.env import environment_info
from leafwet.utils.io import atomic_write_json, atomic_write_text, read_json
from leafwet.utils.paths import resolve_repo_path

RUNS_ROOT = Path("runs")
"""Root of every run folder (relative to the repository root)."""

CONFIG_FILE = "config.yaml"
"""Model configuration of the run."""

META_FILE = "meta.json"
"""Metadata of the run."""

HISTORY_FILE = "history.csv"
"""Per-epoch (or per-fold) history of the run."""

LOG_FILE = "train.log"
"""Log file of the run."""

CHECKPOINT_DIR = "checkpoints"
"""Folder of the network checkpoints."""

OOF_DIR = "oof"
"""Folder of the out-of-fold predictions."""

EVAL_DIR = "eval"
"""Folder of the metrics computed from the OOF predictions."""

SEED_PREFIX = "seed_"
"""Prefix of the seed folder name."""

RUN_HASH_LENGTH = 12
"""Number of hexadecimal characters of :attr:`RunSpec.run_hash`."""


class RunStatus(StrEnum):
    """Lifecycle status stored in ``meta.json``."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RunAction(StrEnum):
    """What to do with a run folder before training."""

    START = "start"
    SKIP = "skip"
    RESUME = "resume"
    CONFLICT = "conflict"


class RunConflictError(RuntimeError):
    """Raised when a run folder holds a run with another configuration."""


@dataclass(frozen=True)
class RunSpec:
    """Everything that defines a run.

    Attributes:
        experiment: Experiment name (first folder level).
        model: Model configuration (after experiment overrides).
        seed: Seed of the run.
        view: Validation view (``"spatial"`` or ``"spatiotemporal"``).
        train_station_fraction: Share of each fold's training stations kept; 1.0 is the common
            contract and is omitted from the hash so old runs stay comparable.
        data_config_hash: :func:`~leafwet.config.config_hash` of the data configuration.
        folds_fingerprint: :attr:`~leafwet.data.splits.Folds.fingerprint` of the folds used.
    """

    experiment: str
    model: ModelConfig
    seed: int
    view: str
    data_config_hash: str
    folds_fingerprint: str
    train_station_fraction: float = 1.0

    @property
    def model_config_hash(self) -> str:
        """Hash of the model configuration alone."""
        return config_hash(self.model)

    @property
    def run_hash(self) -> str:
        """Short stable hash of every element that defines the run."""
        payload = {
            "experiment": self.experiment,
            "model": config_to_dict(self.model),
            "seed": self.seed,
            "view": self.view,
            "data_config_hash": self.data_config_hash,
            "folds_fingerprint": self.folds_fingerprint,
        }
        if self.train_station_fraction != 1.0:
            payload["train_station_fraction"] = self.train_station_fraction
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:RUN_HASH_LENGTH]


@dataclass(frozen=True)
class RunPaths:
    """Paths of the files of one run folder.

    Attributes:
        root: The run folder.
    """

    root: Path

    @classmethod
    def for_spec(cls, spec: RunSpec, runs_root: str | os.PathLike[str] = RUNS_ROOT) -> "RunPaths":
        """Locate the folder of a run.

        Args:
            spec: The run.
            runs_root: Root of the run folders; a relative path is anchored at the repository
                root.

        Returns:
            Paths of ``<runs_root>/<experiment>/<model>/seed_<k>/``.
        """
        root = resolve_repo_path(runs_root) / spec.experiment / spec.model.name
        return cls(root / f"{SEED_PREFIX}{spec.seed}")

    @property
    def config(self) -> Path:
        """``config.yaml``."""
        return self.root / CONFIG_FILE

    @property
    def meta(self) -> Path:
        """``meta.json``."""
        return self.root / META_FILE

    @property
    def history(self) -> Path:
        """``history.csv``."""
        return self.root / HISTORY_FILE

    @property
    def log(self) -> Path:
        """``train.log``."""
        return self.root / LOG_FILE

    @property
    def checkpoints(self) -> Path:
        """``checkpoints/``."""
        return self.root / CHECKPOINT_DIR

    @property
    def oof(self) -> Path:
        """``oof/``."""
        return self.root / OOF_DIR

    @property
    def eval(self) -> Path:
        """``eval/``."""
        return self.root / EVAL_DIR


def _now() -> str:
    """Current UTC time.

    Returns:
        ISO-8601 timestamp with seconds precision.
    """
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_meta(paths: RunPaths) -> dict[str, Any] | None:
    """Read ``meta.json``.

    Args:
        paths: Run folder.

    Returns:
        The metadata, or None if the run has not started.
    """
    return read_json(paths.meta) if paths.meta.is_file() else None


def decide_action(paths: RunPaths, spec: RunSpec) -> RunAction:
    """Decide what to do with a run folder (see module docstring).

    Args:
        paths: Run folder.
        spec: Run to execute.

    Returns:
        The action.
    """
    meta = read_meta(paths)
    if meta is None:
        return RunAction.START
    if meta.get("run_hash") != spec.run_hash:
        return RunAction.CONFLICT
    if meta.get("status") == RunStatus.COMPLETED:
        return RunAction.SKIP
    return RunAction.RESUME


def describe_action(action: RunAction, paths: RunPaths, spec: RunSpec) -> str:
    """One-line human description of a decision (used by ``--dry-run``).

    Args:
        action: Decided action.
        paths: Run folder.
        spec: Run to execute.

    Returns:
        The description.
    """
    reasons = {
        RunAction.START: "new run",
        RunAction.SKIP: "already completed with the same configuration",
        RunAction.RESUME: "unfinished run with the same configuration",
        RunAction.CONFLICT: "folder holds a run with another configuration (nothing will be done)",
    }
    return f"{action.value:8s} {paths.root} [{spec.run_hash}]: {reasons[action]}"


def begin_run(paths: RunPaths, spec: RunSpec, dry_run: bool = False) -> RunAction:
    """Prepare a run folder and return what the caller must do.

    ``start`` writes ``config.yaml`` and ``meta.json`` (status ``running``); ``resume`` marks the
    run as running again and counts the resumption; ``skip`` and ``dry_run`` write nothing.

    Args:
        paths: Run folder.
        spec: Run to execute.
        dry_run: Only decide, never write.

    Returns:
        The action (``start``, ``skip`` or ``resume``).

    Raises:
        RunConflictError: If the folder holds a run with another configuration.
    """
    action = decide_action(paths, spec)
    if action == RunAction.CONFLICT and not dry_run:
        meta = read_meta(paths) or {}
        raise RunConflictError(
            f"{paths.root} holds run {meta.get('run_hash')} but the requested run is "
            f"{spec.run_hash}; use another experiment name, or delete the folder if the team "
            "agreed to discard it"
        )
    if dry_run or action == RunAction.SKIP:
        return action
    if action == RunAction.START:
        paths.root.mkdir(parents=True, exist_ok=True)
        save_config(spec.model, paths.config)
        meta = {
            "experiment": spec.experiment,
            "model": spec.model.name,
            "seed": spec.seed,
            "view": spec.view,
            "run_hash": spec.run_hash,
            "model_config_hash": spec.model_config_hash,
            "data_config_hash": spec.data_config_hash,
            "folds_fingerprint": spec.folds_fingerprint,
            "flags": dict(spec.model.flags),
            "status": RunStatus.RUNNING.value,
            "started_at": _now(),
            "finished_at": None,
            "fit_time_s": None,
            "resumed": 0,
            **environment_info(),
        }
    else:
        meta = read_meta(paths) or {}
        meta.update(status=RunStatus.RUNNING.value, resumed=int(meta.get("resumed", 0)) + 1)
    atomic_write_json(paths.meta, meta)
    return action


def _update_meta(paths: RunPaths, **changes: Any) -> dict[str, Any]:
    """Merge changes into ``meta.json``.

    Args:
        paths: Run folder.
        **changes: Keys to set.

    Returns:
        The updated metadata.

    Raises:
        FileNotFoundError: If the run was never started.
    """
    meta = read_meta(paths)
    if meta is None:
        raise FileNotFoundError(f"{paths.meta} does not exist: call begin_run first")
    meta.update(changes)
    atomic_write_json(paths.meta, meta)
    return meta


def complete_run(
    paths: RunPaths, fit_time_s: float, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Mark a run as completed.

    Args:
        paths: Run folder.
        fit_time_s: Total training time in seconds (summed over resumptions by the caller).
        extra: Additional JSON-serialisable fields (e.g. best epoch).

    Returns:
        The final metadata.
    """
    return _update_meta(
        paths,
        status=RunStatus.COMPLETED.value,
        finished_at=_now(),
        fit_time_s=round(float(fit_time_s), 3),
        **(extra or {}),
    )


def fail_run(paths: RunPaths, error: str) -> dict[str, Any]:
    """Mark a run as failed (it will be resumed by the next call).

    Args:
        paths: Run folder.
        error: Short description of the failure.

    Returns:
        The updated metadata.
    """
    return _update_meta(paths, status=RunStatus.FAILED.value, error=error)


def write_history(paths: RunPaths, rows: list[dict[str, Any]]) -> Path:
    """Write the full history atomically (rewritten at every epoch).

    Args:
        paths: Run folder.
        rows: One dictionary per epoch or fold; columns are the union of their keys, in order
            of first appearance (missing values are left empty).

    Returns:
        Path of ``history.csv``.
    """
    buffer = io.StringIO()
    if rows:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return atomic_write_text(paths.history, buffer.getvalue())


def read_history(paths: RunPaths) -> list[dict[str, str]]:
    """Read ``history.csv``.

    Args:
        paths: Run folder.

    Returns:
        The rows (values as strings); empty if the file does not exist.
    """
    if not paths.history.is_file():
        return []
    with paths.history.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
