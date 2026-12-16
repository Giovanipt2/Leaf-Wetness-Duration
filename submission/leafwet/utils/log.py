"""Logging setup shared by the CLI and the runs.

All project loggers live under the ``leafwet`` namespace. :func:`setup_logging` sends them to the
console and, optionally, to a run's ``train.log``. Calling it again replaces the handlers instead
of stacking them, so re-running commands in the same process never duplicates log lines.

Example:
    ::

        setup_logging(log_file=run_dir / "train.log")
        logger = get_logger(__name__)
        logger.info("fold %d done", fold)
"""

import logging
import os
import sys
from pathlib import Path

ROOT_LOGGER_NAME = "leafwet"
"""Name of the parent logger of every project module."""

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
"""Format of every log line."""

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
"""Timestamp format of every log line."""


def get_logger(name: str) -> logging.Logger:
    """Return a logger inside the project namespace.

    Args:
        name: Usually ``__name__``. Names outside ``leafwet`` are prefixed with it.

    Returns:
        The logger.
    """
    if name != ROOT_LOGGER_NAME and not name.startswith(f"{ROOT_LOGGER_NAME}."):
        name = f"{ROOT_LOGGER_NAME}.{name}"
    return logging.getLogger(name)


def setup_logging(
    level: int | str = logging.INFO,
    log_file: str | os.PathLike[str] | None = None,
) -> logging.Logger:
    """Configure the project root logger.

    Args:
        level: Logging level, as a constant or a name such as ``"DEBUG"``.
        log_file: Optional file that receives the same lines as the console (appended; parent
            folders are created).

    Returns:
        The configured ``leafwet`` root logger.
    """
    root = logging.getLogger(ROOT_LOGGER_NAME)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)
    root.propagate = False
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    root.addHandler(console)
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    return root
