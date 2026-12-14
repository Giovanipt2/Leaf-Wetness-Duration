"""Tests of the logging setup."""

from pathlib import Path

from leafwet.utils.log import ROOT_LOGGER_NAME, get_logger, setup_logging


def test_names_are_put_under_the_project_namespace() -> None:
    """Loggers always live under ``leafwet``."""
    assert get_logger("leafwet.data").name == "leafwet.data"
    assert get_logger("my_script").name == f"{ROOT_LOGGER_NAME}.my_script"


def test_log_file_receives_messages(tmp_path: Path) -> None:
    """Messages reach the optional log file."""
    log_file = tmp_path / "run" / "train.log"
    setup_logging(log_file=log_file)
    get_logger("leafwet.test").info("hello %s", "world")
    assert "hello world" in log_file.read_text(encoding="utf-8")
    setup_logging()  # Close the file handler.


def test_repeated_setup_does_not_duplicate_handlers() -> None:
    """Calling the setup twice keeps a single console handler."""
    setup_logging()
    root = setup_logging()
    assert len(root.handlers) == 1
