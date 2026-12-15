"""Tests of run folders, metadata and run state (start / skip / resume / conflict)."""

from pathlib import Path

import pytest

from leafwet.config import ModelConfig
from leafwet.registry.run import (
    RunAction,
    RunConflictError,
    RunPaths,
    RunSpec,
    RunStatus,
    begin_run,
    complete_run,
    decide_action,
    describe_action,
    fail_run,
    read_history,
    read_meta,
    write_history,
)


def make_spec(**changes: object) -> RunSpec:
    """Build a run spec with optional changes.

    Args:
        **changes: Fields to replace.

    Returns:
        The spec.
    """
    values = {
        "experiment": "internal",
        "model": ModelConfig(name="toy", params={"lr": 0.1}, flags={"physics": True}),
        "seed": 0,
        "view": "spatial",
        "data_config_hash": "data123",
        "folds_fingerprint": "folds123",
    }
    values.update(changes)
    return RunSpec(**values)  # type: ignore[arg-type]


@pytest.fixture
def paths(tmp_path: Path) -> RunPaths:
    """Paths of the default spec under a temporary runs root.

    Args:
        tmp_path: Temporary folder provided by pytest.

    Returns:
        The run paths.
    """
    return RunPaths.for_spec(make_spec(), runs_root=tmp_path)


def test_folder_layout(paths: RunPaths, tmp_path: Path) -> None:
    """Runs live in runs/<experiment>/<model>/seed_<k>/."""
    assert paths.root == tmp_path / "internal" / "toy" / "seed_0"
    assert paths.meta.name == "meta.json" and paths.checkpoints.name == "checkpoints"


def test_start_writes_config_and_meta(paths: RunPaths) -> None:
    """A new run writes its config and a running meta with every identity hash."""
    spec = make_spec()
    assert begin_run(paths, spec) == RunAction.START
    meta = read_meta(paths)
    assert meta is not None and paths.config.is_file()
    assert meta["status"] == RunStatus.RUNNING
    assert meta["run_hash"] == spec.run_hash
    assert meta["folds_fingerprint"] == "folds123" and meta["data_config_hash"] == "data123"
    assert meta["flags"] == {"physics": True}
    assert {"git", "machine"} <= set(meta)


def test_unfinished_run_is_resumed_and_counted(paths: RunPaths) -> None:
    """Running or failed runs with the same spec are resumed."""
    spec = make_spec()
    begin_run(paths, spec)
    assert decide_action(paths, spec) == RunAction.RESUME
    fail_run(paths, "out of memory")
    assert begin_run(paths, spec) == RunAction.RESUME
    meta = read_meta(paths)
    assert meta is not None and meta["resumed"] == 1 and meta["status"] == RunStatus.RUNNING


def test_completed_run_is_skipped_and_untouched(paths: RunPaths) -> None:
    """A completed run is skipped and its meta is not rewritten."""
    spec = make_spec()
    begin_run(paths, spec)
    complete_run(paths, fit_time_s=12.3456, extra={"best_epoch": 4})
    before = paths.meta.read_bytes()
    assert begin_run(paths, spec) == RunAction.SKIP
    assert paths.meta.read_bytes() == before
    meta = read_meta(paths)
    assert meta is not None and meta["fit_time_s"] == 12.346 and meta["best_epoch"] == 4


@pytest.mark.parametrize(
    "change",
    [
        {"model": ModelConfig(name="toy", params={"lr": 0.2})},
        {"folds_fingerprint": "other"},
        {"data_config_hash": "other"},
        {"view": "spatiotemporal"},
    ],
)
def test_other_configuration_in_the_same_folder_is_a_conflict(
    paths: RunPaths, change: dict[str, object]
) -> None:
    """Same folder, different identity: refused, nothing overwritten."""
    begin_run(paths, make_spec())
    other = make_spec(**change)
    assert decide_action(paths, other) == RunAction.CONFLICT
    before = paths.meta.read_bytes()
    with pytest.raises(RunConflictError):
        begin_run(paths, other)
    assert paths.meta.read_bytes() == before


def test_dry_run_never_writes(paths: RunPaths) -> None:
    """A dry run only reports the decision."""
    spec = make_spec()
    assert begin_run(paths, spec, dry_run=True) == RunAction.START
    assert not paths.root.exists()
    assert "new run" in describe_action(RunAction.START, paths, spec)


def test_reduced_station_fraction_is_part_of_the_run_identity() -> None:
    """Changing the station share changes the run hash; the default keeps the old identity."""
    full = make_spec()
    assert full.run_hash == make_spec(train_station_fraction=1.0).run_hash
    assert full.run_hash != make_spec(train_station_fraction=0.5).run_hash


def test_dry_run_reports_conflict_without_raising(paths: RunPaths) -> None:
    """A dry run on a conflicting folder returns CONFLICT instead of raising."""
    begin_run(paths, make_spec())
    assert begin_run(paths, make_spec(seed=0, view="spatiotemporal"), dry_run=True) == (
        RunAction.CONFLICT
    )


def test_history_round_trip(paths: RunPaths) -> None:
    """History rows are written and read back (values as strings)."""
    rows = [{"epoch": 0, "valid_metric": 2.5}, {"epoch": 1, "valid_metric": 2.1}]
    write_history(paths, rows)
    assert read_history(paths) == [
        {"epoch": "0", "valid_metric": "2.5"},
        {"epoch": "1", "valid_metric": "2.1"},
    ]


def test_completing_an_unstarted_run_raises(paths: RunPaths) -> None:
    """Metadata updates need a started run."""
    with pytest.raises(FileNotFoundError):
        complete_run(paths, fit_time_s=1.0)
