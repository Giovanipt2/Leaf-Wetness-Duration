"""Tests of the run leaderboard and of the version warnings (DEC-016)."""

from pathlib import Path

from leafwet.evaluation.aggregate import collect_runs, leaderboard, version_warnings
from leafwet.utils.io import atomic_write_json


def fake_run(
    root: Path,
    experiment: str,
    seed: int,
    cb_mae: float,
    folds: str = "f1",
    host: str = "laptop",
) -> None:
    """Write the meta and metrics of a completed run.

    Args:
        root: Runs root.
        experiment: Experiment name.
        seed: Seed.
        cb_mae: Climate-balanced MAE.
        folds: Folds fingerprint.
        host: Machine name.
    """
    folder = root / experiment / "toy" / f"seed_{seed}"
    meta = {
        "experiment": experiment,
        "model": "toy",
        "seed": seed,
        "view": "spatial",
        "status": "completed",
        "fit_time_s": 1.0,
        "folds_fingerprint": folds,
        "data_config_hash": "d1",
        "run_hash": f"{experiment}{seed}",
        "machine": {"hostname": host, "cuda_device": None},
        "cost": {"fit_time_s": 1.0, "predict_ms_per_1k_rows": 2.0, "n_parameters": 100},
    }
    atomic_write_json(folder / "meta.json", meta)
    metrics = {"climate_balanced_mae": cb_mae, "mae": cb_mae, "bias": 0.0, "outside_mae": None}
    atomic_write_json(folder / "eval" / "metrics.json", metrics)


def test_leaderboard_averages_seeds_and_ranks(tmp_path: Path) -> None:
    """Seeds are averaged per configuration and the best configuration comes first."""
    fake_run(tmp_path, "giovani_a", 0, 3.0)
    fake_run(tmp_path, "giovani_a", 1, 3.2)
    fake_run(tmp_path, "abdel_b", 0, 2.9)
    table = leaderboard(collect_runs(tmp_path))
    assert list(table["experiment"]) == ["abdel_b", "giovani_a"]
    assert table.loc[1, "n_seeds"] == 2 and abs(table.loc[1, "cb_mae"] - 3.1) < 1e-9


def test_prefix_filter(tmp_path: Path) -> None:
    """Experiments can be filtered by prefix (e.g. a member's runs)."""
    fake_run(tmp_path, "giovani_a", 0, 3.0)
    fake_run(tmp_path, "abdel_b", 0, 2.9)
    assert set(collect_runs(tmp_path, "abdel")["experiment"]) == {"abdel_b"}


def test_mixed_fold_versions_are_flagged(tmp_path: Path) -> None:
    """Runs made with different folds trigger a warning."""
    fake_run(tmp_path, "a", 0, 3.0, folds="f1")
    fake_run(tmp_path, "b", 0, 3.0, folds="f2")
    warnings = version_warnings(collect_runs(tmp_path))
    assert len(warnings) == 1 and "folds_fingerprint" in warnings[0]
    fake_run(tmp_path, "b", 0, 3.0, folds="f1")
    assert version_warnings(collect_runs(tmp_path)) == []


def test_empty_root_gives_empty_tables(tmp_path: Path) -> None:
    """No run, no rows, no warning."""
    runs = collect_runs(tmp_path)
    assert runs.empty and leaderboard(runs).empty and version_warnings(runs) == []


def test_cost_columns_are_in_the_leaderboard(tmp_path: Path) -> None:
    """Cost summaries of meta.json appear as leaderboard columns."""
    fake_run(tmp_path, "a", 0, 3.0)
    table = leaderboard(collect_runs(tmp_path))
    assert table.loc[0, "predict_ms_per_1k_rows"] == 2.0 and table.loc[0, "n_parameters"] == 100
    assert {"flops_per_sample", "model_size_bytes"} <= set(table.columns)


def test_mixed_machines_are_flagged(tmp_path: Path) -> None:
    """Times from two machines are not comparable: a warning says so."""
    fake_run(tmp_path, "a", 0, 3.0, host="laptop")
    fake_run(tmp_path, "b", 0, 3.0, host="t4-container")
    warnings = version_warnings(collect_runs(tmp_path))
    assert len(warnings) == 1 and "machines" in warnings[0]
