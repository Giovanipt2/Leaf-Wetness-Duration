"""Predict the test stations with the saved fold checkpoints of a completed run.

The run folder holds ``config.yaml``, ``meta.json``, ``checkpoints/fold_<k>/best.pt`` and
``oof/fold_<k>.parquet``. For each fold, the preprocessing statistics (imputation medians, means,
standard deviations) are re-learned from that fold's training stations only (never from test
data), the network is rebuilt from the run configuration and loaded from ``best.pt``, and the test
inputs are cleaned with the common data contract (:func:`leafwet.data.prepare.prepare_inputs`).
The saved fold models' predictions are averaged into the Kaggle submission (``id,dh``).

Example::

    uv run python scripts/predict_test_folds.py \
        --run runs/yanis_gru_tuning/yanis_bigru/seed_0 --check-oof
"""

import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from leafwet.config import ModelConfig, config_hash, load_config, load_data_config
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import (
    DAILY_SUBDIR,
    DATE_COLUMN,
    HOUR_COLUMN,
    HOURLY_SUBDIR,
    STATION_COLUMN,
    STATIONS_FILE,
    TEST_STATION_IDS,
    TEST_SUBDIR,
    TEST_YEARS,
)
from leafwet.data.loaders import (
    load_train_bundle,
    read_daily_file,
    read_hourly_file,
    read_stations,
)
from leafwet.data.prepare import prepare_inputs, prepare_training, strip_targets
from leafwet.data.splits import load_folds
from leafwet.models.registry import get_model_class
from leafwet.models.yanis_bigru import BiGRUNetwork
from leafwet.models.yanis_bigru_MoE import BiGRUMoENetwork
from leafwet.registry.run import RunPaths, read_meta
from leafwet.training.runner import fold_bundles
from leafwet.utils.device import resolve_device
from leafwet.utils.io import atomic_path
from leafwet.utils.log import setup_logging
from leafwet.utils.paths import resolve_repo_path

MIN_DH = 0.0
"""Smallest possible daily wetness duration (hours)."""

MAX_DH = 24.0
"""Largest possible daily wetness duration (hours)."""

OOF_TOLERANCE = 1e-2
"""Largest allowed difference between recomputed and saved OOF predictions (hours)."""


def load_test_bundle(
    raw_dir: str | Path, station_ids: Iterable[str] = sorted(TEST_STATION_IDS)
) -> DataBundle:
    """Read the test inputs of some stations, without any leakage guard or statistics.

    Test inputs are only read for prediction; the returned bundle keeps empty target columns and
    is cleaned later with the training-fold settings.

    Args:
        raw_dir: Folder with the competition files (containing ``test/``).
        station_ids: Stations to load (the 14 test stations by default).

    Returns:
        The bundle of the selected test stations over the test years.

    Raises:
        ValueError: If a station is unknown, has no test file, or a non-test year is present.
    """
    folder = resolve_repo_path(raw_dir) / TEST_SUBDIR
    stations = read_stations(folder)
    ids = sorted(station_ids)
    known = set(stations[STATION_COLUMN])
    missing = sorted(set(ids) - known)
    if missing:
        raise ValueError(f"stations missing from {folder / STATIONS_FILE}: {missing}")
    daily_files = [folder / DAILY_SUBDIR / f"{station}.csv" for station in ids]
    hourly_files = [folder / HOURLY_SUBDIR / f"{station}.csv" for station in ids]
    missing_files = [str(path) for path in (*daily_files, *hourly_files) if not path.is_file()]
    if missing_files:
        raise ValueError(f"missing test files: {missing_files}")
    daily = pd.concat([read_daily_file(path) for path in daily_files], ignore_index=True)
    hourly = pd.concat([read_hourly_file(path) for path in hourly_files], ignore_index=True)
    daily = daily.sort_values([STATION_COLUMN, DATE_COLUMN], ignore_index=True)
    hourly = hourly.sort_values([STATION_COLUMN, DATE_COLUMN, HOUR_COLUMN], ignore_index=True)
    years = set(daily[DATE_COLUMN].dt.year)
    unexpected = sorted(int(year) for year in years - set(TEST_YEARS))
    if unexpected:
        raise ValueError(f"unexpected years in test daily files: {unexpected}")
    return DataBundle(
        daily=daily,
        hourly=hourly,
        stations=stations[stations[STATION_COLUMN].isin(ids)].reset_index(drop=True),
    )


def build_network(model: Any, model_name: str) -> torch.nn.Module:
    """Rebuild the network of a saved fold with the architecture of the run configuration.

    Args:
        model: Model instance whose scaling has just been learned from a training fold.
        model_name: Registered model name of the run.

    Returns:
        The network on the model's device, ready to receive ``best.pt`` weights.

    Raises:
        ValueError: If the model architecture is not supported by this script.
    """
    if model_name == "yanis_bigru":
        network: torch.nn.Module = BiGRUNetwork(
            model.n_channels_,
            model.n_static_,
            hidden_size=int(model._param("hidden_size")),
            num_layers=int(model._param("num_layers")),
            static_size=int(model._param("static_size")),
            head_size=int(model._param("head_size")),
            dropout=float(model._param("dropout")),
        )
    elif model_name == "yanis_bigru_MoE":
        network = BiGRUMoENetwork(
            model.n_channels_,
            model.n_static_,
            hidden_size=int(model._param("hidden_size")),
            num_layers=int(model._param("num_layers")),
            static_size=int(model._param("static_size")),
            head_size=int(model._param("head_size")),
            dropout=float(model._param("dropout")),
            num_experts=int(model._param("num_experts")),
            top_k=int(model._param("top_k")),
        )
    else:
        raise ValueError(f"unsupported model for fold checkpoint prediction: {model_name}")
    return network.to(model.device_)


def load_fold_model(
    model_config: ModelConfig,
    meta: dict[str, Any],
    train_bundle: DataBundle,
    checkpoint: Path,
    device: str,
) -> Any:
    """Learn a fold's scaling from its training data and load its best checkpoint.

    Args:
        model_config: Configuration saved in the run folder.
        meta: Run metadata (seed, model name).
        train_bundle: Prepared training bundle of the fold (no test data).
        checkpoint: Path of ``checkpoints/fold_<k>/best.pt``.
        device: Torch device string (``"auto"`` resolves to CUDA, MPS or CPU).

    Returns:
        The fitted-weight model ready to predict.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If the checkpoint has no model weights.
    """
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
    model_class = get_model_class(model_config.name)
    model = model_class(model_config.params, model_config.flags, int(meta["seed"]))
    model.device_ = resolve_device(device)
    inputs = model._prepare(train_bundle, learn=True)
    model.n_channels_, model.n_static_ = inputs[0].shape[2], inputs[2].shape[1]
    del inputs
    network = build_network(model, model_config.name)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model" not in state:
        raise ValueError(f"{checkpoint}: no 'model' weights in checkpoint")
    network.load_state_dict(state["model"])
    network.eval()
    model.net_ = network
    return model


def check_oof(
    model: Any,
    valid_bundle: DataBundle,
    run_paths: RunPaths,
    fold: int,
    label: str,
) -> float:
    """Check that a reloaded fold model reproduces its saved OOF predictions.

    Args:
        model: Reloaded fold model.
        valid_bundle: Validation bundle of the fold, with truth (targets are ignored).
        run_paths: Run folder paths.
        fold: Fold index.
        label: Text prefix of the report line.

    Returns:
        Maximum absolute difference (hours).

    Raises:
        ValueError: If predictions cannot be aligned or differ above :data:`OOF_TOLERANCE`.
    """
    predictions = np.clip(model.predict(strip_targets(valid_bundle)), MIN_DH, MAX_DH)
    oof = pd.read_parquet(run_paths.oof / f"fold_{fold}.parquet")
    recomputed = valid_bundle.daily[[STATION_COLUMN, DATE_COLUMN]].assign(recomputed=predictions)
    merged = recomputed.merge(
        oof[[STATION_COLUMN, DATE_COLUMN, "dh_pred"]],
        on=[STATION_COLUMN, DATE_COLUMN],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(valid_bundle.daily):
        raise ValueError(f"fold {fold}: OOF file does not match the validation days")
    difference = np.abs(merged["recomputed"].to_numpy() - merged["dh_pred"].to_numpy())
    max_diff = float(difference.max()) if len(difference) else 0.0
    print(f"fold {fold}: {label} OOF check max|diff| = {max_diff:.2e} h ({len(merged)} days)")
    if max_diff > OOF_TOLERANCE:
        raise ValueError(f"fold {fold}: reloaded model differs from saved OOF by {max_diff:.3g} h")
    return max_diff


def build_submission(
    test_bundle: DataBundle, predictions: np.ndarray, sample_path: Path | None
) -> pd.DataFrame:
    """Build the Kaggle ``id,dh`` frame, aligned with the sample submission when available.

    Args:
        test_bundle: Test bundle that was predicted.
        predictions: One prediction (hours) per ``test_bundle.daily`` row.
        sample_path: ``sample_submission.csv`` path, or None.

    Returns:
        The submission frame with columns ``id`` and ``dh``.

    Raises:
        ValueError: If predictions are invalid or the rows do not match the sample submission.
    """
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(values) != len(test_bundle.daily):
        raise ValueError(f"{len(values)} predictions for {len(test_bundle.daily)} test days")
    if not np.isfinite(values).all():
        raise ValueError("test predictions contain NaN or infinite values")
    values = np.clip(values, MIN_DH, MAX_DH)
    daily = test_bundle.daily
    frame = pd.DataFrame(
        {
            "id": daily[STATION_COLUMN].astype(str)
            + "_"
            + daily[DATE_COLUMN].dt.strftime("%Y-%m-%d"),
            "dh": values,
        }
    )
    if frame["id"].duplicated().any():
        raise ValueError("several predictions for the same station-day")
    if sample_path is None or not sample_path.is_file():
        return frame.sort_values("id", ignore_index=True)
    sample = pd.read_csv(sample_path, dtype={"id": str})
    if set(sample["id"]) != set(frame["id"]):
        missing = sorted(set(sample["id"]) - set(frame["id"]))[:3]
        extra = sorted(set(frame["id"]) - set(sample["id"]))[:3]
        raise ValueError(
            f"test rows differ from sample submission: missing {missing}, extra {extra}"
        )
    submission = sample[["id"]].merge(frame, on="id", how="left", validate="one_to_one")
    if submission["dh"].isna().any():
        raise ValueError("some sample submission rows have no prediction")
    return submission


def main() -> int:
    """Run the fold-ensemble prediction and write the submission CSV.

    Returns:
        Exit code 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="completed run folder")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="competition raw folder (default: configs/data.yaml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="submission CSV (default: submissions/<experiment>_folds.csv)",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=None,
        help="sample_submission.csv for row order/validation "
        "(default: <raw-dir>/sample_submission.csv)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="torch device override (default: model config 'device', usually auto)",
    )
    parser.add_argument(
        "--aggregate",
        choices=("mean", "median"),
        default="mean",
        help="how fold predictions are combined (default: mean)",
    )
    parser.add_argument(
        "--check-oof",
        action="store_true",
        help="also recompute each fold's OOF and check it matches the saved file",
    )
    args = parser.parse_args()
    setup_logging()

    run_paths = RunPaths(resolve_repo_path(args.run))
    meta = read_meta(run_paths)
    if meta is None:
        raise FileNotFoundError(f"{run_paths.root}: no meta.json (run not started)")
    if meta.get("status") != "completed":
        raise ValueError(f"{run_paths.root}: run status is {meta.get('status')!r}, not completed")
    model_config = load_config(ModelConfig, run_paths.config)
    if model_config.name != meta.get("model"):
        raise ValueError(
            f"{run_paths.root}: config model {model_config.name} != {meta.get('model')}"
        )
    if config_hash(model_config) != meta.get("model_config_hash"):
        raise ValueError(f"{run_paths.root}: config.yaml does not match the run's config hash")
    data_config = load_data_config()
    if config_hash(data_config) != meta.get("data_config_hash"):
        raise ValueError(f"{run_paths.root}: configs/data.yaml does not match the run's data hash")
    folds = load_folds()
    if folds.fingerprint != meta.get("folds_fingerprint"):
        raise ValueError(f"{run_paths.root}: configs/folds.yaml does not match the run's folds")

    raw_dir = resolve_repo_path(args.raw_dir if args.raw_dir is not None else data_config.raw_dir)
    sample_path = (
        resolve_repo_path(args.sample)
        if args.sample is not None
        else raw_dir / "sample_submission.csv"
    )
    device = args.device or str(model_config.params.get("device", "auto"))
    view = str(meta.get("view", "spatial"))

    prepared = prepare_training(load_train_bundle(raw_dir), data_config, model_config.data)
    test_bundle = strip_targets(
        prepare_inputs(load_test_bundle(raw_dir), data_config, model_config.data)
    )
    print(
        f"run {meta.get('experiment')} / {model_config.name} seed {meta.get('seed')} "
        f"({len(folds.validation_stations(0))} stations/fold): "
        f"{len(test_bundle.daily)} test days, device {device}"
    )

    fold_predictions = []
    for fold in range(folds.n_folds):
        train_fit, _, valid_bundle, _ = fold_bundles(prepared, folds, fold, view)
        model = load_fold_model(
            model_config,
            meta,
            train_fit,
            run_paths.checkpoints / f"fold_{fold}" / "best.pt",
            device,
        )
        if args.check_oof:
            check_oof(model, valid_bundle, run_paths, fold, "reloaded")
        predictions = np.clip(model.predict(test_bundle), MIN_DH, MAX_DH)
        fold_predictions.append(predictions)
        print(
            f"fold {fold}: test mean {predictions.mean():.3f} h, "
            f"std {predictions.std():.3f} h, "
            f"range [{predictions.min():.2f}, {predictions.max():.2f}]"
        )
        del model

    stacked = np.stack(fold_predictions, axis=0)
    ensemble = np.median(stacked, axis=0) if args.aggregate == "median" else stacked.mean(axis=0)
    spread = stacked.std(axis=0)
    print(
        f"ensemble ({args.aggregate} of {len(fold_predictions)} folds): "
        f"mean {ensemble.mean():.3f} h, std {ensemble.std():.3f} h, "
        f"between-fold std mean {spread.mean():.3f} h, "
        f"min {ensemble.min():.3f} h, max {ensemble.max():.3f} h"
    )
    submission = build_submission(test_bundle, ensemble, sample_path)
    out_path = resolve_repo_path(
        args.out
        if args.out is not None
        else Path("submissions") / f"{meta.get('experiment')}_folds.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(out_path) as tmp_path:
        submission.to_csv(tmp_path, index=False)
    print(f"wrote {out_path} ({len(submission)} rows, columns {list(submission.columns)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
