"""Command-line interface ``lw`` of the research harness.

Each phase of the project adds its own sub-command here (``download-data``, ``verify-data``,
``make-folds``, ``train``, ``evaluate``, ``aggregate``...). The parser is built with
:mod:`argparse` so the CLI adds no third-party dependency.

Example:
    Show the available commands::

        uv run lw --help
"""

import argparse
from collections.abc import Sequence

from leafwet import __version__

PROGRAM_NAME = "lw"
"""Name of the console script, as declared in ``pyproject.toml``."""

DESCRIPTION = "Leaf wetness duration research harness (Hackathon 2026)."
"""One-line description shown at the top of ``lw --help``."""


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with every registered sub-command.

    Returns:
        The configured parser. Sub-commands store their handler in the ``handler`` attribute
        of the parsed namespace.
    """
    parser = argparse.ArgumentParser(prog=PROGRAM_NAME, description=DESCRIPTION)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_subparsers(dest="command", title="commands", metavar="<command>")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run the selected sub-command.

    Args:
        argv: Arguments without the program name. ``None`` reads them from ``sys.argv``.

    Returns:
        The process exit code: ``0`` on success.

    Raises:
        SystemExit: Raised by :mod:`argparse` for ``--help``, ``--version`` or invalid
            arguments.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))
