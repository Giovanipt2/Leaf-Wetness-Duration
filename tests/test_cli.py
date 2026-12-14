"""Tests of the ``lw`` commands on the committed configuration (no training, no download)."""

from pathlib import Path

import pytest

from leafwet import cli


def run_cli(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    """Run ``lw`` in-process.

    Args:
        args: Command-line arguments.
        capsys: Pytest output capture.

    Returns:
        Exit code and printed output.
    """
    code = cli.main(args)
    return code, capsys.readouterr().out


def test_models_lists_the_baselines(capsys: pytest.CaptureFixture[str]) -> None:
    """``lw models`` lists every template model."""
    code, out = run_cli(["models"], capsys)
    assert code == 0
    assert {"baseline_median", "baseline_lightgbm", "baseline_mlp"} <= set(out.split())


def test_make_folds_reports_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    """The committed folds are exactly what ``lw make-folds`` produces."""
    code, out = run_cli(["make-folds"], capsys)
    assert code == 0 and "unchanged" in out


def test_train_dry_run_skips_committed_reference_runs(capsys: pytest.CaptureFixture[str]) -> None:
    """The committed reference run has the same identity as a fresh dry run (reproducible hash)."""
    code, out = run_cli(["train", "--experiment", "baseline_lightgbm", "--dry-run"], capsys)
    assert code == 0 and out.startswith("skip")


def test_aggregate_shows_reference_runs(capsys: pytest.CaptureFixture[str]) -> None:
    """``lw aggregate`` ranks the committed reference runs without warnings."""
    code, out = run_cli(["aggregate", "--experiment", "baseline_"], capsys)
    assert code == 0
    assert "baseline_lightgbm" in out and "baseline_median" in out
    assert "warning" not in out


def test_verify_data_fails_on_an_empty_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing files make ``lw verify-data`` fail with a hint."""
    code, out = run_cli(["verify-data", "--raw-dir", str(tmp_path)], capsys)
    assert code == 1 and "missing:" in out and "lw download-data" in out


def test_unknown_command_exits_with_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    """An unknown command is rejected by argparse with exit code 2."""
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["no-such-command"])
    assert exit_info.value.code == 2
