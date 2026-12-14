"""Smoke tests: the package imports and the ``lw`` command line answers."""

import pytest

import leafwet
from leafwet import cli


def test_package_exposes_installed_version() -> None:
    """The package version is read from the installed distribution metadata."""
    assert leafwet.__version__
    assert leafwet.__version__ != "0.0.0+unknown"


def test_cli_help_exits_successfully(capsys: pytest.CaptureFixture[str]) -> None:
    """``lw --help`` prints the usage and exits with code 0."""
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    assert cli.PROGRAM_NAME in capsys.readouterr().out


def test_cli_version_prints_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    """``lw --version`` prints the package version and exits with code 0."""
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert leafwet.__version__ in capsys.readouterr().out


def test_cli_without_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    """``lw`` without a sub-command prints the help and returns 0."""
    assert cli.main([]) == 0
    assert "usage:" in capsys.readouterr().out


def test_download_errors_become_exit_code_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An expected data error prints a one-line message and returns 1, without a traceback."""
    from leafwet.data import download

    def fail(*args: object) -> None:
        """Simulate a manifest mismatch.

        Args:
            *args: Ignored.

        Raises:
            DataMismatchError: Always.
        """
        raise download.DataMismatchError("files differ")

    monkeypatch.setattr(download, "download_data", fail)
    assert cli.main(["download-data"]) == 1
    assert "error: files differ" in capsys.readouterr().out
