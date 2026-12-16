"""Turn the code kit's predictions into a validated Kaggle submission file (ablation study).

The organisers' ``run.py`` writes one row per station-day of the test folder (``station_id``,
``date``, ``dh``); Kaggle expects ``id`` = ``<station_id>_<date>`` in the order of
``sample_submission.csv``. The ablation scores must come from the handed-in model with each
contribution disabled, so these files are produced by the kit itself
(``scripts/kit_ablation.sh``).

Usage::

    uv run python scripts/kit_to_kaggle.py --input RAW.csv --output SUBMISSION.csv
"""

import argparse

import pandas as pd

from leafwet.evaluation.submission import validate_submission
from leafwet.utils.paths import resolve_repo_path

SAMPLE = "data/raw/sample_submission.csv"
"""Kaggle sample submission (ids and their order)."""


def main() -> None:
    """Convert, align on the sample ids, validate and write."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="run.py output (station_id, date, dh)")
    parser.add_argument("--output", required=True, help="Kaggle file to write")
    args = parser.parse_args()
    raw = pd.read_csv(resolve_repo_path(args.input), dtype={"station_id": str})
    raw["id"] = raw["station_id"] + "_" + pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    sample = pd.read_csv(resolve_repo_path(SAMPLE))
    submission = sample[["id"]].merge(raw[["id", "dh"]], on="id", how="left")
    check = validate_submission(submission, sample)
    if not check.ok:
        raise SystemExit(f"invalid submission: {check.problems}")
    submission.to_csv(resolve_repo_path(args.output), index=False, float_format="%.4f")
    print(f"{args.output}: valid ({check.n_rows} rows, mean dh {check.mean_dh:.3f} h)")


if __name__ == "__main__":
    main()
