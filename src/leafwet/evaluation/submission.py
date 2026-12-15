"""Kaggle submission files: build, validate, write (DEC-056).

Format (PROJECT_DEFINITION §2): columns ``id,dh``; ``id`` = ``<station_id>_<YYYY-MM-DD>``;
exactly the ids of ``sample_submission.csv`` (9,898 rows: the 14 test stations, 2024 and 2026
up to 7 December), in the same order; ``dh`` in [0, 24], no missing value. A file that fails
:func:`validate_submission` must never be submitted (3 submissions per day for the team).
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from leafwet.data.constants import DATE_COLUMN, STATION_COLUMN
from leafwet.utils.io import atomic_path
from leafwet.utils.paths import resolve_repo_path

SAMPLE_FILE = "sample_submission.csv"
"""Sample submission of the competition (inside the raw data folder)."""

ID_COLUMN = "id"
"""Submission id column."""

TARGET_COLUMN = "dh"
"""Submission value column."""

SUBMISSIONS_DIR = Path("submissions")
"""Folder of the submission files (CSV files are git-ignored; ``log.csv`` is committed)."""

MIN_DH = 0.0
"""Smallest valid value."""

MAX_DH = 24.0
"""Largest valid value."""


@dataclass(frozen=True)
class SubmissionCheck:
    """Result of :func:`validate_submission`.

    Attributes:
        ok: True if every check passed.
        problems: Description of each failed check.
        n_rows: Rows of the file.
        mean_dh: Mean prediction (sanity check, hours).
    """

    ok: bool
    problems: tuple[str, ...]
    n_rows: int
    mean_dh: float


def build_submission(predictions: pd.DataFrame) -> pd.DataFrame:
    """Turn ``station_id``, ``date``, ``dh`` predictions into the ``id,dh`` format.

    Args:
        predictions: One row per predicted station-day.

    Returns:
        Frame with ``id`` and ``dh``.
    """
    dates = pd.to_datetime(predictions[DATE_COLUMN]).dt.strftime("%Y-%m-%d")
    ids = predictions[STATION_COLUMN].astype(str) + "_" + dates
    return pd.DataFrame({ID_COLUMN: ids.to_numpy(), TARGET_COLUMN: predictions["dh"].to_numpy()})


def validate_submission(submission: pd.DataFrame, sample: pd.DataFrame) -> SubmissionCheck:
    """Check a submission against the sample submission.

    Args:
        submission: Frame with ``id`` and ``dh``.
        sample: The competition's ``sample_submission.csv``.

    Returns:
        The check result (never raises on a bad file).
    """
    problems = []
    if list(submission.columns) != [ID_COLUMN, TARGET_COLUMN]:
        problems.append(f"columns must be ['id', 'dh'], got {list(submission.columns)}")
    if len(submission) != len(sample):
        problems.append(f"{len(submission)} rows, expected {len(sample)}")
    if submission.get(ID_COLUMN) is not None:
        ids = submission[ID_COLUMN]
        if ids.duplicated().any():
            problems.append(f"{int(ids.duplicated().sum())} duplicated ids")
        missing = set(sample[ID_COLUMN]) - set(ids)
        extra = set(ids) - set(sample[ID_COLUMN])
        if missing:
            problems.append(f"{len(missing)} sample ids missing (e.g. {sorted(missing)[:3]})")
        if extra:
            problems.append(f"{len(extra)} ids not in the sample (e.g. {sorted(extra)[:3]})")
    mean = float("nan")
    if TARGET_COLUMN in submission:
        values = pd.to_numeric(submission[TARGET_COLUMN], errors="coerce")
        if values.isna().any():
            problems.append("dh has missing or non-numeric values")
        elif ((values < MIN_DH) | (values > MAX_DH)).any():
            problems.append("dh outside [0, 24]")
        if values.notna().any():
            mean = float(values.mean())
    return SubmissionCheck(not problems, tuple(problems), len(submission), mean)


def read_sample(raw_dir: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the competition's sample submission.

    Args:
        raw_dir: Raw data folder.

    Returns:
        The sample (ids as strings).
    """
    path = resolve_repo_path(raw_dir) / SAMPLE_FILE
    return pd.read_csv(path, dtype={ID_COLUMN: str})


def write_submission(submission: pd.DataFrame, sample: pd.DataFrame, path: Path) -> Path:
    """Write a submission in the sample's id order, atomically.

    Args:
        submission: Frame with ``id`` and ``dh`` (any order).
        sample: The sample submission (defines the order).
        path: Destination CSV.

    Returns:
        The destination path.
    """
    ordered = sample[[ID_COLUMN]].merge(submission, on=ID_COLUMN, how="left", validate="1:1")
    ordered[TARGET_COLUMN] = np.round(ordered[TARGET_COLUMN].astype(float), 4)
    with atomic_path(path) as tmp_path:
        ordered.to_csv(tmp_path, index=False)
    return path
