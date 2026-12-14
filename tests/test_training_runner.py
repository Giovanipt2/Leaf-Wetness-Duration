"""End-to-end tests of the CV runner on synthetic data (train, skip, resume, failures)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leafwet.config import ExperimentConfig, ModelConfig
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.splits import Folds, build_folds
from leafwet.models.registry import get_model_class
from leafwet.registry.run import RunAction, RunPaths, read_meta
from leafwet.training.runner import train_experiment
from tests.synthetic import write_station_folder

GROUPS = {
    "12232002": "2",
    "33550003": "4",
    "45234009": "3",
    "34154004": "8",
    "49249001": "4",
    "44026001": "outside",
}
"""Synthetic stations and their climate groups."""

N_FOLDS = 3
"""Number of folds in the tests."""


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> DataBundle:
    """Guarded synthetic training bundle.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        The bundle.
    """
    raw = tmp_path_factory.mktemp("raw")
    write_station_folder(raw / TRAIN_SUBDIR, list(GROUPS), [2022, 2023, 2025], days_per_year=20)
    return load_train_bundle(raw)


@pytest.fixture
def folds() -> Folds:
    """Three climate-balanced folds over the synthetic stations.

    Returns:
        The folds.
    """
    return build_folds(GROUPS, N_FOLDS, seed=0, holdout_years=(2023, 2025))


def run(
    bundle: DataBundle,
    folds: Folds,
    runs_root: Path,
    model: str = "baseline_median",
    params: dict | None = None,
    dry_run: bool = False,
    view: str = "spatial",
) -> list:
    """Train one synthetic experiment.

    Args:
        bundle: Training bundle.
        folds: Folds.
        runs_root: Root of the run folders.
        model: Model name.
        params: Model parameters.
        dry_run: Only decide.
        view: Validation view.

    Returns:
        The run outcomes.
    """
    return train_experiment(
        ExperimentConfig(name="exp", model=model, seeds=(0,), view=view),
        ModelConfig(name=model, params=params or {}),
        data_config_hash="data",
        folds=folds,
        groups=GROUPS,
        load_bundle=lambda: bundle,
        runs_root=str(runs_root),
        dry_run=dry_run,
    )


def test_full_run_writes_every_artefact(bundle: DataBundle, folds: Folds, tmp_path: Path) -> None:
    """A run writes config, meta, history, per-fold and merged OOF, and eval files."""
    (outcome,) = run(bundle, folds, tmp_path)
    paths = outcome.paths
    assert outcome.action == RunAction.START and outcome.metrics is not None
    for path in (paths.config, paths.meta, paths.history, paths.log):
        assert path.is_file(), path
    assert len(list(paths.oof.glob("fold_*.parquet"))) == N_FOLDS
    oof = pd.read_parquet(paths.oof / "predictions.parquet")
    assert len(oof) == len(bundle.daily)
    assert set(oof.columns) == {"station_id", "date", "dh_true", "dh_pred", "fold"}
    assert oof["dh_pred"].between(0, 24).all()
    assert {"metrics.json", "per_station.csv", "per_climate.csv", "per_month.csv"} <= {
        p.name for p in paths.eval.iterdir()
    }
    meta = read_meta(paths)
    assert meta is not None and meta["status"] == "completed" and meta["fit_time_s"] >= 0


def test_second_call_skips(bundle: DataBundle, folds: Folds, tmp_path: Path) -> None:
    """A completed run is skipped."""
    run(bundle, folds, tmp_path)
    (outcome,) = run(bundle, folds, tmp_path)
    assert outcome.action == RunAction.SKIP and outcome.metrics is None


def test_dry_run_writes_nothing(bundle: DataBundle, folds: Folds, tmp_path: Path) -> None:
    """A dry run creates no folder."""
    (outcome,) = run(bundle, folds, tmp_path, dry_run=True)
    assert outcome.action == RunAction.START and not outcome.paths.root.exists()


def test_failed_run_resumes_at_the_missing_fold(
    bundle: DataBundle, folds: Folds, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash in fold 1 marks the run failed; the next call keeps fold 0 and finishes."""
    model_class = get_model_class("baseline_median")
    original_fit = model_class.fit
    calls = {"n": 0}

    def flaky_fit(
        self: object,
        train: DataBundle,
        valid: DataBundle | None = None,
        work_dir: object = None,
    ) -> object:
        """Fail on the second fold of the first attempt.

        Args:
            self: Model.
            train: Training bundle.
            valid: Validation bundle.
            work_dir: Work folder.

        Returns:
            The fitted model.

        Raises:
            RuntimeError: On the second call.
        """
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated crash")
        return original_fit(self, train, valid, work_dir)

    monkeypatch.setattr(model_class, "fit", flaky_fit)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run(bundle, folds, tmp_path)
    paths = RunPaths(tmp_path / "exp" / "baseline_median" / "seed_0")
    meta = read_meta(paths)
    assert meta is not None and meta["status"] == "failed"
    fold0 = paths.oof / "fold_0.parquet"
    stamp = fold0.stat().st_mtime_ns
    (outcome,) = run(bundle, folds, tmp_path)
    assert outcome.action == RunAction.RESUME
    assert fold0.stat().st_mtime_ns == stamp
    assert calls["n"] == 2 + (N_FOLDS - 1)


def test_median_of_best_iterations_is_recorded(
    bundle: DataBundle, folds: Folds, tmp_path: Path
) -> None:
    """GBDT runs record the median best iteration for the final model (DEC-025)."""
    params = {"num_boost_round": 30, "early_stopping_rounds": 5, "min_data_in_leaf": 5}
    (outcome,) = run(bundle, folds, tmp_path, model="baseline_lightgbm", params=params)
    meta = read_meta(outcome.paths)
    assert meta is not None and 1 <= meta["median_best_iteration"] <= 30


def test_spatiotemporal_view_scores_hold_out_years_only(
    bundle: DataBundle, folds: Folds, tmp_path: Path
) -> None:
    """The spatio-temporal OOF covers only the hold-out years."""
    (outcome,) = run(bundle, folds, tmp_path, view="spatiotemporal")
    oof = pd.read_parquet(outcome.paths.oof / "predictions.parquet")
    assert set(oof["date"].dt.year) == {2023, 2025}


def test_nan_predictions_fail_the_run(
    bundle: DataBundle, folds: Folds, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NaN predictions are refused and the run is marked failed."""
    model_class = get_model_class("baseline_median")
    monkeypatch.setattr(model_class, "predict", lambda self, b: np.full(len(b.daily), np.nan))
    with pytest.raises(ValueError, match="NaN"):
        run(bundle, folds, tmp_path)
    meta = read_meta(RunPaths(tmp_path / "exp" / "baseline_median" / "seed_0"))
    assert meta is not None and meta["status"] == "failed"


def test_cost_is_recorded_per_fold_and_per_run(
    bundle: DataBundle, folds: Folds, tmp_path: Path
) -> None:
    """history.csv has the cost columns and meta.json the run cost summary (DEC-029)."""
    from leafwet.evaluation.cost import COST_FIELDS
    from leafwet.registry.run import read_history

    (outcome,) = run(bundle, folds, tmp_path)
    history = read_history(outcome.paths)
    assert len(history) == N_FOLDS and set(COST_FIELDS) <= set(history[0])
    meta = read_meta(outcome.paths)
    assert meta is not None
    assert meta["cost"]["n_parameters"] == 1 and meta["cost"]["predict_time_s"] >= 0
    assert meta["cost"]["fit_time_s"] == pytest.approx(meta["fit_time_s"], abs=1e-3)
