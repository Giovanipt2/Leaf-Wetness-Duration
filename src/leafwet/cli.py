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
    _add_fold_commands(commands)
    _add_model_commands(commands)
    return parser


def _add_model_commands(commands: argparse._SubParsersAction) -> None:
    """Register ``models``, ``train``, ``evaluate`` and ``aggregate``.

    Args:
        commands: Sub-parser collection of the top-level parser.
    """
    models = commands.add_parser("models", help="list the registered models")
    models.set_defaults(handler=_run_models)

    train = commands.add_parser(
        "train", help="train an experiment on the common folds (configs/experiments/<name>.yaml)"
    )
    train.add_argument("--experiment", required=True, help="experiment name")
    train.add_argument("--dry-run", action="store_true", help="only show what would be done")
    train.set_defaults(handler=_run_train)

    tune = commands.add_parser(
        "tune",
        help="Optuna search of an experiment's 'search' space, then train the best configuration",
    )
    tune.add_argument("--experiment", required=True, help="experiment name (with a 'search')")
    tune.add_argument("--trials", type=int, default=None, help="total trials (default: YAML)")
    tune.add_argument(
        "--timeout-minutes", type=float, default=None, help="time limit (default: YAML; 0 = none)"
    )
    tune.add_argument(
        "--no-train", action="store_true", help="only search; do not train the best configuration"
    )
    tune.set_defaults(handler=_run_tune)

    evaluate = commands.add_parser(
        "evaluate", help="recompute eval/ of the completed runs of an experiment from oof/"
    )
    evaluate.add_argument("--experiment", required=True, help="experiment name")
    evaluate.set_defaults(handler=_run_evaluate)

    aggregate = commands.add_parser(
        "aggregate", help="leaderboard of the completed runs (mean over seeds)"
    )
    aggregate.add_argument("--experiment", default=None, help="keep experiments with this prefix")
    aggregate.add_argument("--out", type=Path, default=None, help="also write the table as CSV")
    aggregate.set_defaults(handler=_run_aggregate)

    compare = commands.add_parser(
        "compare",
        help="paired station-bootstrap comparison of two runs on the main subset (B − A)",
    )
    compare.add_argument(
        "--a", required=True, help="run A: experiment (mean of its seeds) or experiment:seed"
    )
    compare.add_argument(
        "--b", required=True, help="run B: experiment (mean of its seeds) or experiment:seed"
    )
    compare.set_defaults(handler=_run_compare)

    ensemble = commands.add_parser(
        "ensemble",
        help="MAE-optimal weights of several configurations (honest nested OOF), as a run",
    )
    ensemble.add_argument("--name", required=True, help="experiment name of the ensemble")
    ensemble.add_argument(
        "--members", nargs="+", required=True, help="member specs (experiment or expA+expB)"
    )
    ensemble.add_argument("--method", default="weights", choices=["weights", "mean"])
    ensemble.set_defaults(handler=_run_ensemble)

    postprocess = commands.add_parser(
        "postprocess", help="median map / snap to 0 h on a run's OOF (honest nested fit), as a run"
    )
    postprocess.add_argument("--name", required=True, help="experiment name of the result")
    postprocess.add_argument("--input", required=True, help="source spec (experiment or a+b)")
    postprocess.add_argument("--method", default="both", choices=["map", "snap", "both"])
    postprocess.set_defaults(handler=_run_postprocess)

    predict = commands.add_parser(
        "predict",
        help="train the final models of an experiment's seeds and write a validated submission",
    )
    predict.add_argument(
        "--experiment", required=True, help="experiment with completed runs, or expA+expB (mean)"
    )
    predict.set_defaults(handler=_run_predict)

    submit = commands.add_parser(
        "submit", help="re-validate a submission file and send it to Kaggle (needs --confirm)"
    )
    submit.add_argument("--file", type=Path, required=True, help="submission CSV")
    submit.add_argument("--message", required=True, help="Kaggle submission description")
    submit.add_argument(
        "--confirm", action="store_true", help="really submit (3 per day for the whole team)"
    )
    submit.set_defaults(handler=_run_submit)


def _run_models(args: argparse.Namespace) -> int:
    """Run ``lw models``.

    Args:
        args: Parsed arguments (none used).

    Returns:
        Exit code 0.
    """
    from leafwet.models.registry import available_models

    for name in available_models():
        print(name)
    return 0


def _run_train(args: argparse.Namespace) -> int:
    """Run ``lw train``.

    Args:
        args: Parsed arguments (``experiment``, ``dry_run``).

    Returns:
        Exit code 0 on success, 1 on a run conflict.
    """
    from leafwet.config import load_data_config, load_experiment_config, load_model_config
    from leafwet.data.climate import load_station_groups
    from leafwet.data.loaders import load_train_bundle
    from leafwet.data.splits import load_folds
    from leafwet.registry.run import RunConflictError
    from leafwet.training.runner import train_experiment

    experiment = load_experiment_config(args.experiment)
    model = load_model_config(experiment.model, overrides=experiment.overrides)
    data_config = load_data_config()
    try:
        outcomes = train_experiment(
            experiment,
            model,
            data_config=data_config,
            folds=load_folds(),
            groups=load_station_groups(),
            load_bundle=lambda: load_train_bundle(data_config.raw_dir),
            dry_run=args.dry_run,
        )
    except RunConflictError as error:
        print(f"error: {error}")
        return 1
    for outcome in outcomes:
        if outcome.metrics is not None:
            print(f"{outcome.paths.root}: {_headline_text(outcome.metrics)}")
    return 0


def _run_tune(args: argparse.Namespace) -> int:
    """Run ``lw tune``.

    Args:
        args: Parsed arguments (``experiment``, ``trials``, ``timeout_minutes``, ``no_train``).

    Returns:
        Exit code 0 on success, 1 on an invalid search space or a run conflict.
    """
    from leafwet.config import (
        ExperimentConfig,
        load_data_config,
        load_experiment_config,
        load_model_config,
    )
    from leafwet.data.climate import load_station_groups
    from leafwet.data.loaders import load_train_bundle
    from leafwet.data.prepare import prepare_training
    from leafwet.data.splits import load_folds
    from leafwet.registry.run import RunConflictError
    from leafwet.training.runner import train_experiment
    from leafwet.tuning.search import check_search_space, tune_experiment
    from leafwet.utils.log import setup_logging

    experiment = load_experiment_config(args.experiment)
    try:
        check_search_space(experiment.search)
    except ValueError as error:
        print(f"error: {error}")
        return 1
    model = load_model_config(experiment.model, overrides=experiment.overrides)
    data_config, folds, groups = load_data_config(), load_folds(), load_station_groups()
    bundle = load_train_bundle(data_config.raw_dir)
    setup_logging()
    result = tune_experiment(
        experiment,
        model,
        prepare_training(bundle, data_config, model.data),
        folds,
        groups,
        trials=args.trials,
        timeout_minutes=args.timeout_minutes,
    )
    print(
        f"{result.folder}: best cb_mae_main {result.best_value:.4f} h after "
        f"{result.n_trials} trials (best.yaml, trials.csv)"
    )
    if args.no_train:
        return 0
    best = ExperimentConfig(
        name=experiment.name,
        model=experiment.model,
        seeds=experiment.seeds,
        view=experiment.view,
        overrides=result.best_overrides,
    )
    try:
        outcomes = train_experiment(
            best,
            load_model_config(best.model, overrides=best.overrides),
            data_config=data_config,
            folds=folds,
            groups=groups,
            load_bundle=lambda: bundle,
        )
    except RunConflictError as error:
        print(f"error: {error} (the best configuration changed: use a new experiment name)")
        return 1
    for outcome in outcomes:
        if outcome.metrics is not None:
            print(f"{outcome.paths.root}: {_headline_text(outcome.metrics)}")
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    """Run ``lw compare``.

    Args:
        args: Parsed arguments (``a``, ``b``).

    Returns:
        Exit code 0, or 1 if the runs cannot be compared.
    """
    from leafwet.data.climate import load_station_groups
    from leafwet.evaluation.compare import INTERVAL, load_oof, paired_comparison

    try:
        result = paired_comparison(load_oof(args.a), load_oof(args.b), load_station_groups())
    except ValueError as error:
        print(f"error: {error}")
        return 1
    low, high = result.interval
    print(f"A {args.a}: cb_mae_main {result.metric_a:.4f} h")
    print(f"B {args.b}: cb_mae_main {result.metric_b:.4f} h")
    print(
        f"B − A = {result.difference:+.4f} h, {INTERVAL[1] - INTERVAL[0]:.0f} % interval "
        f"[{low:+.4f}, {high:+.4f}], B better in {result.share_b_better:.0%} of the replicates "
        f"({result.n_stations} stations, {result.n_days} common days)"
    )
    print(result.per_type.round(4).to_string())
    return 0


def _run_ensemble(args: argparse.Namespace) -> int:
    """Run ``lw ensemble``: weights, honest OOF run, and the test file if members have one.

    Args:
        args: Parsed arguments (``name``, ``members``, ``method``).

    Returns:
        Exit code 0, or 1 if a member cannot be loaded.
    """
    import pandas as pd

    from leafwet.config import load_data_config
    from leafwet.data.climate import load_station_groups
    from leafwet.evaluation.compare import load_oof
    from leafwet.evaluation.ensemble import (
        align_members,
        combine_test_predictions,
        nested_weights,
        write_virtual_run,
    )
    from leafwet.evaluation.submission import (
        SUBMISSIONS_DIR,
        read_sample,
        validate_submission,
        write_submission,
    )
    from leafwet.registry.run import RUNS_ROOT
    from leafwet.utils.io import read_json
    from leafwet.utils.paths import resolve_repo_path

    groups = load_station_groups()
    try:
        oofs = {member: load_oof(member) for member in args.members}
    except ValueError as error:
        print(f"error: {error}")
        return 1
    frame = align_members(oofs)
    result = nested_weights(frame, args.members, groups, args.method)
    first = args.members[0].split("+")[0].split(":")[0]
    reference = read_json(next(resolve_repo_path(RUNS_ROOT / first).glob("*/seed_*/meta.json")))
    paths = write_virtual_run(result, args.name, groups, reference)
    metrics = read_json(paths.eval / "metrics.json")
    print(f"{paths.root}: {_headline_text(metrics)}  ({len(frame)} common days)")
    for member, weight in zip(result.members, result.final_weights, strict=True):
        print(f"  weight {weight:.3f}  {member}")
    print(f"  weights per fold (learned on the other folds): {result.fold_weights}")
    files = [
        resolve_repo_path(SUBMISSIONS_DIR / f"{member.replace('+', '__')}.csv")
        for member in args.members
    ]
    missing = [file.name for file in files if not file.is_file()]
    if missing:
        print(f"no test file yet for {missing}: run `lw predict` for them, then this command")
        return 0
    sample = read_sample(load_data_config().raw_dir)
    path = resolve_repo_path(SUBMISSIONS_DIR / f"{args.name}.csv")
    write_submission(combine_test_predictions(files, result.final_weights), sample, path)
    check = validate_submission(pd.read_csv(path, dtype={"id": str}), sample)
    status = "valid" if check.ok else f"INVALID {list(check.problems)}"
    print(f"{path}: {status} ({check.n_rows} rows, mean dh {check.mean_dh:.3f} h)")
    return 0 if check.ok else 1


def _run_postprocess(args: argparse.Namespace) -> int:
    """Run ``lw postprocess``: honest corrected OOF as a run, and the corrected test file.

    Args:
        args: Parsed arguments (``name``, ``input``, ``method``).

    Returns:
        Exit code 0, or 1 if the source cannot be loaded or the test file is invalid.
    """
    import pandas as pd

    from leafwet.config import load_data_config
    from leafwet.data.climate import load_station_groups
    from leafwet.evaluation.compare import load_oof
    from leafwet.evaluation.ensemble import write_derived_run
    from leafwet.evaluation.postprocess import nested_postprocess
    from leafwet.evaluation.submission import (
        SUBMISSIONS_DIR,
        read_sample,
        validate_submission,
        write_submission,
    )
    from leafwet.registry.run import RUNS_ROOT
    from leafwet.utils.io import read_json
    from leafwet.utils.paths import resolve_repo_path

    groups = load_station_groups()
    try:
        oof = load_oof(args.input)
    except ValueError as error:
        print(f"error: {error}")
        return 1
    corrected, final, thresholds = nested_postprocess(oof, groups, args.method)
    first = args.input.split("+")[0].split(":")[0]
    reference = read_json(next(resolve_repo_path(RUNS_ROOT / first).glob("*/seed_*/meta.json")))
    extra = {
        "source": args.input,
        "method": args.method,
        "final_threshold": final.threshold,
        "fold_thresholds": thresholds,
        "map_points": len(final.median_map.centres) if final.median_map is not None else 0,
    }
    paths = write_derived_run(corrected, args.name, "postprocess", groups, reference, extra)
    metrics = read_json(paths.eval / "metrics.json")
    print(f"{paths.root}: {_headline_text(metrics)}")
    print(f"  snap threshold {final.threshold} h (per fold: {thresholds})")
    source_file = resolve_repo_path(SUBMISSIONS_DIR / f"{args.input.replace('+', '__')}.csv")
    if not source_file.is_file():
        print(f"no test file {source_file.name}: run `lw predict` or `lw ensemble` first")
        return 0
    raw = pd.read_csv(source_file, dtype={"id": str})
    corrected_test = raw.assign(dh=final.apply(raw["dh"].to_numpy()))
    sample = read_sample(load_data_config().raw_dir)
    path = resolve_repo_path(SUBMISSIONS_DIR / f"{args.name}.csv")
    write_submission(corrected_test, sample, path)
    check = validate_submission(pd.read_csv(path, dtype={"id": str}), sample)
    status = "valid" if check.ok else f"INVALID {list(check.problems)}"
    print(f"{path}: {status} ({check.n_rows} rows, mean dh {check.mean_dh:.3f} h)")
    return 0 if check.ok else 1


def _run_predict(args: argparse.Namespace) -> int:
    """Run ``lw predict``.

    Args:
        args: Parsed arguments (``experiment``).

    Returns:
        Exit code 0 if the written file passes every check, 1 otherwise.
    """
    import pandas as pd

    from leafwet.config import load_data_config
    from leafwet.evaluation.submission import (
        SUBMISSIONS_DIR,
        build_submission,
        read_sample,
        validate_submission,
        write_submission,
    )
    from leafwet.inference import predict_experiment
    from leafwet.utils.log import setup_logging
    from leafwet.utils.paths import resolve_repo_path

    setup_logging()
    data_config = load_data_config()
    predictions = predict_experiment(args.experiment, data_config)
    sample = read_sample(data_config.raw_dir)
    path = resolve_repo_path(SUBMISSIONS_DIR / f"{args.experiment.replace('+', '__')}.csv")
    write_submission(build_submission(predictions), sample, path)
    check = validate_submission(pd.read_csv(path, dtype={"id": str}), sample)
    by_station = predictions.groupby("station_id")["dh"].mean().round(2).to_dict()
    print(f"{path}: {check.n_rows} rows, mean dh {check.mean_dh:.3f} h")
    print(f"mean per station: {by_station}")
    if not check.ok:
        print("INVALID — do not submit:")
        for problem in check.problems:
            print(f"  - {problem}")
        return 1
    print("valid: every check passed (columns, ids and order, range, no missing value)")
    return 0


def _run_submit(args: argparse.Namespace) -> int:
    """Run ``lw submit``: validate again, then submit through the Kaggle CLI and log it.

    Args:
        args: Parsed arguments (``file``, ``message``, ``confirm``).

    Returns:
        Exit code 0 on a submitted (or dry-run valid) file, 1 otherwise.
    """
    import datetime
    import hashlib
    import os
    import subprocess

    import pandas as pd
    from dotenv import find_dotenv, load_dotenv

    from leafwet.config import load_data_config
    from leafwet.data.constants import COMPETITION_SLUG
    from leafwet.evaluation.submission import SUBMISSIONS_DIR, read_sample, validate_submission
    from leafwet.utils.paths import resolve_repo_path

    path = resolve_repo_path(args.file)
    check = validate_submission(
        pd.read_csv(path, dtype={"id": str}), read_sample(load_data_config().raw_dir)
    )
    if not check.ok:
        print(f"INVALID — not submitted: {list(check.problems)}")
        return 1
    print(f"{path}: valid ({check.n_rows} rows, mean dh {check.mean_dh:.3f} h)")
    if not args.confirm:
        print("dry run: add --confirm to submit (3 submissions per day for the whole team)")
        return 0
    load_dotenv(find_dotenv(usecwd=True))
    command = ["kaggle", "competitions", "submit", "-c", COMPETITION_SLUG, "-f", str(path)]
    result = subprocess.run(
        [*command, "-m", args.message], capture_output=True, text=True, env=os.environ.copy()
    )
    print(result.stdout.strip() or result.stderr.strip())
    if result.returncode != 0:
        return 1
    log = resolve_repo_path(SUBMISSIONS_DIR / "log.csv")
    row = pd.DataFrame(
        [
            {
                "submitted_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
                "mean_dh": round(check.mean_dh, 4),
                "message": args.message,
            }
        ]
    )
    row.to_csv(log, mode="a", header=not log.is_file(), index=False)
    print(f"logged in {log}")
    return 0


def _headline_text(metrics: dict) -> str:
    """One-line summary of a run's metrics (ranking metric first).

    Args:
        metrics: Headline metrics (``eval/metrics.json``).

    Returns:
        E.g. ``main 2.7530 h | clean 2.9730 h | all days 3.1380 h``.
    """
    parts = [
        ("main", metrics.get("cb_mae_main")),
        ("clean", metrics.get("cb_mae_clean")),
        ("all days", metrics.get("climate_balanced_mae")),
    ]
    return " | ".join(
        f"{name} {value:.4f} h" if value is not None else f"{name} n/a" for name, value in parts
    )


def _run_evaluate(args: argparse.Namespace) -> int:
    """Run ``lw evaluate``.

    Args:
        args: Parsed arguments (``experiment``).

    Returns:
        Exit code 0, or 1 if the experiment has no completed run.
    """
    from leafwet.data.climate import load_station_groups
    from leafwet.evaluation.aggregate import collect_runs
    from leafwet.evaluation.evaluate import evaluate_run
    from leafwet.registry.run import RunPaths, RunStatus

    runs = collect_runs(experiment_prefix=None)
    runs = runs[(runs["experiment"] == args.experiment)] if not runs.empty else runs
    done = runs[runs["status"] == RunStatus.COMPLETED] if not runs.empty else runs
    if done.empty:
        print(f"no completed run for experiment '{args.experiment}'")
        return 1
    groups = load_station_groups()
    for path in done["path"]:
        metrics = evaluate_run(RunPaths(Path(path)), groups)
        print(f"{path}: {_headline_text(metrics)}")
    return 0


def _run_aggregate(args: argparse.Namespace) -> int:
    """Run ``lw aggregate``.

    Args:
        args: Parsed arguments (``experiment`` prefix, ``out``).

    Returns:
        Exit code 0, or 1 if there is nothing to show.
    """
    import pandas as pd

    from leafwet.evaluation.aggregate import collect_runs, leaderboard, version_warnings
    from leafwet.utils.io import atomic_write_text
    from leafwet.utils.paths import resolve_repo_path

    runs = collect_runs(experiment_prefix=args.experiment)
    table = leaderboard(runs)
    if table.empty:
        print("no completed run found")
        return 1
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    for warning in version_warnings(runs):
        print(f"warning: {warning}")
    if args.out is not None:
        atomic_write_text(resolve_repo_path(args.out), table.to_csv(index=False))
    return 0


def _add_fold_commands(commands: argparse._SubParsersAction) -> None:
    """Register ``make-folds``.

    Args:
        commands: Sub-parser collection of the top-level parser.
    """
    make_folds = commands.add_parser(
        "make-folds",
        help="generate configs/folds.yaml from the station climates and configs/data.yaml",
    )
    make_folds.add_argument(
        "--force",
        action="store_true",
        help="overwrite an existing fold file with different content (makes old runs incomparable)",
    )
    make_folds.set_defaults(handler=_run_make_folds)


def _run_make_folds(args: argparse.Namespace) -> int:
    """Run ``lw make-folds``.

    Args:
        args: Parsed arguments (``force``).

    Returns:
        Exit code 0 on success, 1 if the existing fold file differs and ``--force`` is absent
        or the climate file does not cover exactly the training stations.
    """
    from leafwet.config import load_data_config
    from leafwet.data.climate import load_station_groups
    from leafwet.data.constants import STATION_COLUMN, TRAIN_SUBDIR
    from leafwet.data.loaders import read_stations
    from leafwet.data.splits import FOLDS_PATH, build_folds, folds_to_yaml, save_folds
    from leafwet.utils.paths import resolve_repo_path

    data_config = load_data_config()
    groups = load_station_groups()
    train_dir = resolve_repo_path(data_config.raw_dir) / TRAIN_SUBDIR
    if train_dir.is_dir():
        stations = set(read_stations(train_dir)[STATION_COLUMN])
        if stations != set(groups):
            print(f"error: the climate file does not match the stations of {train_dir}")
            return 1
    folds = build_folds(
        groups, data_config.n_folds, data_config.fold_seed, data_config.holdout_years
    )
    out = resolve_repo_path(FOLDS_PATH)
    if out.exists() and out.read_text(encoding="utf-8") == folds_to_yaml(folds):
        print(f"{out}: unchanged (fingerprint {folds.fingerprint})")
        return 0
    if out.exists() and not args.force:
        print(f"error: {out} exists with other folds; use --force only if the team agreed")
        return 1
    save_folds(folds, out)
    for fold in range(folds.n_folds):
        members = folds.validation_stations(fold)
        climates = " ".join(sorted(folds.groups[s] for s in members))
        print(f"fold {fold}: {len(members)} stations, climates {climates}")
    print(f"wrote {out} (fingerprint {folds.fingerprint})")
    return 0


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
