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
from pathlib import Path

from leafwet import __version__
from leafwet.data.constants import DEFAULT_RAW_DIR, MANIFEST_PATH
from leafwet.utils.log import setup_logging

BYTES_PER_MB = 1e6
"""Conversion factor used to print data sizes."""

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
    commands = parser.add_subparsers(dest="command", title="commands", metavar="<command>")
    _add_data_commands(commands)
    return parser


def _add_data_commands(commands: argparse._SubParsersAction) -> None:
    """Register ``download-data`` and ``verify-data``.

    Args:
        commands: Sub-parser collection of the top-level parser.
    """
    download = commands.add_parser(
        "download-data",
        help="download the competition files into data/raw (skips files already there)",
    )
    download.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    download.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    download.add_argument("--force", action="store_true", help="download and copy everything again")
    download.add_argument(
        "--update-manifest",
        action="store_true",
        help="accept new Kaggle files and rewrite the manifest (data updated by the organisers)",
    )
    download.set_defaults(handler=_run_download_data)

    verify = commands.add_parser("verify-data", help="check data/raw against the manifest")
    verify.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    verify.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    verify.add_argument("--full", action="store_true", help="also compare SHA-256 hashes")
    verify.set_defaults(handler=_run_verify_data)


def _run_download_data(args: argparse.Namespace) -> int:
    """Run ``lw download-data``.

    Args:
        args: Parsed arguments (``raw_dir``, ``manifest``, ``force``, ``update_manifest``).

    Returns:
        Exit code 0 on success, 1 if the data could not be obtained or verified.
    """
    from leafwet.data.download import DataMismatchError, KaggleAccessError, download_data

    try:
        report = download_data(args.raw_dir, args.manifest, args.force, args.update_manifest)
    except (DataMismatchError, KaggleAccessError) as error:
        print(f"error: {error}")
        return 1
    action = "already present" if report.skipped else f"{len(report.copied)} copied"
    print(
        f"{report.total_files} files ({report.total_bytes / BYTES_PER_MB:.1f} MB) in "
        f"{args.raw_dir}: {action}"
    )
    return 0


def _run_verify_data(args: argparse.Namespace) -> int:
    """Run ``lw verify-data``.

    Args:
        args: Parsed arguments (``raw_dir``, ``manifest``, ``full``).

    Returns:
        Exit code 0 if the raw folder matches the manifest, 1 otherwise.
    """
    from leafwet.data.download import COUNTS_KEY, find_problems, load_manifest
    from leafwet.utils.paths import resolve_repo_path

    manifest_file = resolve_repo_path(args.manifest)
    raw_dir = resolve_repo_path(args.raw_dir)
    manifest = load_manifest(manifest_file)
    if manifest is None:
        print(f"no manifest at {manifest_file}: run `lw download-data` first")
        return 1
    problems = find_problems(raw_dir, manifest, check_hash=args.full)
    for problem in problems:
        print(problem)
    counts = ", ".join(f"{folder}: {n}" for folder, n in manifest[COUNTS_KEY].items())
    status = "OK" if not problems else f"{len(problems)} problem(s)"
    print(f"{raw_dir}: {status} ({counts})")
    if problems:
        print("fix: `lw download-data` (use `--force` if some files have a hash mismatch)")
    return 0 if not problems else 1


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
    setup_logging()
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    return int(handler(args))
