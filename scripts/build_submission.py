"""Build the hand-in folder ``submission/`` for the selected ensemble (Phase 5, DEC-064).

Generated content (never edit it by hand; re-run this script instead):

* ``submission/final_config.json``: the members' seed runs (saved configuration with the CV
  median training length, as ``lw predict`` uses them), the ensemble weights of the ensemble run
  and the median maps (refitted, deterministically, on the OOF predictions exactly as
  ``lw postprocess`` fits its final map), with their provenance;
* ``submission/leafwet/``: a copy of ``src/leafwet`` (the same code as the research harness);
* ``submission/configs/``: the data configuration and the station climates the code reads;
* ``submission/requirements.txt``: exact pins of the packages the kit imports.

Hand-written: ``submission/model.py`` (the kit interface) and, if any, ``external_data.md``.

Check: the ensemble map applied to the ensemble's test file must reproduce the frozen candidate
file exactly, so the kit's post-processing is the one that was cross-validated.

Usage::

    uv run python scripts/build_submission.py
"""

import shutil
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from leafwet.data.climate import load_station_groups
from leafwet.evaluation.compare import load_oof
from leafwet.evaluation.postprocess import fit_postprocessor
from leafwet.inference import final_config, seed_runs
from leafwet.kit import (
    ENSEMBLE_MAP,
    GBDT_MEMBER,
    GBDT_ONLY_MAP,
    SEQUENCE_MEMBER,
    SPEC_FILE,
    KitSpec,
    MemberRun,
    write_kit_spec,
)
from leafwet.registry.run import read_meta
from leafwet.utils.io import read_json
from leafwet.utils.paths import resolve_repo_path

MEMBERS = {
    SEQUENCE_MEMBER: (
        "giovani_seq_gru_tune",
        "giovani_seq_gru_seeds12",
        "giovani_seq_gru_seeds34",
        "giovani_seq_gru_seeds59",
    ),
    GBDT_MEMBER: ("giovani_gbdt_lgbm_s5_combined",),
}
"""Member name → experiments whose completed seed runs form the member (ensemble e5)."""

ENSEMBLE_RUN = "giovani_ens_e5"
"""Ensemble run holding the final weights (keys: member specs joined by ``+``)."""

FROZEN_CANDIDATE = Path("submissions/candidate_2026-12-16_ens_e5_pp_map.csv")
"""Frozen Kaggle candidate the kit must reproduce (post-processing check)."""

ENSEMBLE_TEST_FILE = Path("submissions/giovani_ens_e5.csv")
"""Ensemble test predictions before the median map."""

SUBMISSION_DIR = Path("submission")
"""Hand-in folder."""

PACKAGE_SOURCE = Path("src/leafwet")
"""Harness package copied into the hand-in folder."""

SHIPPED_CONFIGS = (Path("configs/data.yaml"), Path("configs/stations_climate.yaml"))
"""Configuration files the kit reads (relative to the hand-in root)."""

REQUIREMENTS = ("lightgbm", "numpy", "pandas", "PyYAML", "scipy", "torch")
"""Distributions the kit imports (exact versions of the development environment)."""

MAP_TOLERANCE = 1e-6
"""Largest allowed difference with the frozen candidate (hours; CSV rounding aside)."""


def member_runs(experiments: tuple[str, ...]) -> list[MemberRun]:
    """Seed runs of a member as the final models train them.

    Args:
        experiments: Experiments whose completed seeds form the member.

    Returns:
        One :class:`MemberRun` per seed run.
    """
    runs = []
    for experiment in experiments:
        for paths in seed_runs(experiment):
            config = final_config(paths)
            seed = int((read_meta(paths) or {})["seed"])
            source = str(paths.root.relative_to(resolve_repo_path(".")))
            params, data = dict(config.params), asdict(config.data)
            runs.append(MemberRun(config.name, seed, params, data, source))
    return runs


def median_maps() -> dict[str, dict[str, list[float]]]:
    """Final median maps of the ensemble and of LightGBM alone.

    Returns:
        Map name → centres and values.
    """
    groups = load_station_groups()
    sources = {ENSEMBLE_MAP: ENSEMBLE_RUN, GBDT_ONLY_MAP: "+".join(MEMBERS[GBDT_MEMBER])}
    maps = {}
    for name, spec in sources.items():
        fitted = fit_postprocessor(load_oof(spec), groups, "map").median_map
        maps[name] = {"centres": fitted.centres.tolist(), "values": fitted.values.tolist()}
    return maps


def ensemble_weights() -> dict[str, float]:
    """Final weights of the ensemble run, keyed by member name.

    Returns:
        Member name → weight.

    Raises:
        ValueError: If the ensemble's members differ from :data:`MEMBERS`.
    """
    meta = read_json(resolve_repo_path("runs") / ENSEMBLE_RUN / "ensemble/seed_0/meta.json")
    by_spec = meta["final_weights"]
    weights = {name: by_spec.get("+".join(experiments)) for name, experiments in MEMBERS.items()}
    if None in weights.values() or len(by_spec) != len(MEMBERS):
        raise ValueError(f"{ENSEMBLE_RUN} members {sorted(by_spec)} differ from {MEMBERS}")
    return {name: float(weight) for name, weight in weights.items()}


def check_map(spec: KitSpec) -> float:
    """Largest difference between the kit's post-processing and the frozen candidate.

    Args:
        spec: Built specification.

    Returns:
        The largest absolute difference (hours).

    Raises:
        ValueError: If it exceeds the CSV rounding of the candidate.
    """
    raw = pd.read_csv(resolve_repo_path(ENSEMBLE_TEST_FILE))
    frozen = pd.read_csv(resolve_repo_path(FROZEN_CANDIDATE))
    points = spec.maps[ENSEMBLE_MAP]
    mapped = np.clip(np.interp(raw["dh"], points["centres"], points["values"]), 0.0, 24.0)
    difference = float(np.max(np.abs(mapped - frozen["dh"].to_numpy())))
    if difference > 1e-3 + MAP_TOLERANCE:
        raise ValueError(f"kit map differs from the frozen candidate by {difference:.4f} h")
    return difference


def vendor(target: Path) -> None:
    """Copy the harness package and the configuration files into the hand-in folder.

    Args:
        target: Hand-in folder.
    """
    package = target / PACKAGE_SOURCE.name
    if package.exists():
        shutil.rmtree(package)
    shutil.copytree(
        resolve_repo_path(PACKAGE_SOURCE),
        package,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for config in SHIPPED_CONFIGS:
        destination = target / config
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolve_repo_path(config), destination)


def write_requirements(target: Path) -> None:
    """Write the exact pins of the imported distributions.

    Args:
        target: Hand-in folder.
    """
    lines = [f"{name}=={version(name)}" for name in sorted(REQUIREMENTS, key=str.lower)]
    (target / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Build the specification, vendor the code and write the requirements."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    members = {name: member_runs(experiments) for name, experiments in MEMBERS.items()}
    spec = KitSpec(
        members=members,
        weights=ensemble_weights(),
        maps=median_maps(),
        provenance={
            "ensemble_run": ENSEMBLE_RUN,
            "members": {name: list(experiments) for name, experiments in MEMBERS.items()},
            "frozen_candidate": str(FROZEN_CANDIDATE),
            "commit": commit,
            "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    difference = check_map(spec)
    target = resolve_repo_path(SUBMISSION_DIR)
    write_kit_spec(spec, target / SPEC_FILE)
    vendor(target)
    write_requirements(target)
    counts = {name: len(runs) for name, runs in members.items()}
    print(f"members {counts}, weights {spec.weights}, map check {difference:.2e} h")
    print(f"wrote {target / SPEC_FILE}, {target / PACKAGE_SOURCE.name}/, configs, requirements")


if __name__ == "__main__":
    main()
