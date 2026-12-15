"""Tests of the final models, test predictions and submission files (DEC-056)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leafwet.config import DataConfig, ExperimentConfig, ModelConfig
from leafwet.data.constants import TEST_SUBDIR, TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.splits import build_folds
from leafwet.evaluation.compare import average_seed_predictions
from leafwet.evaluation.submission import build_submission, validate_submission, write_submission
from leafwet.inference import final_config, load_prediction_bundle, predict_experiment, seed_runs
from leafwet.training.runner import train_experiment
from tests.synthetic import write_station_folder

GROUPS = {"12232002": "2", "33550003": "4", "45234009": "3", "34154004": "8", "44026001": "outside"}
"""Synthetic training stations."""

TEST_STATIONS = ["39130003", "84007004"]
"""Two of the real test-station ids, written as synthetic test files."""


@pytest.fixture(scope="module")
def raw(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic raw folder with ``train/`` and ``test/``.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        The raw folder.
    """
    folder = tmp_path_factory.mktemp("raw")
    write_station_folder(folder / TRAIN_SUBDIR, list(GROUPS), [2022, 2023, 2025], 20)
    write_station_folder(folder / TEST_SUBDIR, TEST_STATIONS, [2024, 2026], 5)
    return folder


def test_final_model_uses_the_cv_median_and_predicts_the_test_stations(
    raw: Path, tmp_path: Path
) -> None:
    """The final fit uses the median best iteration; predictions cover the test station-days."""
    bundle = load_train_bundle(raw)
    model = ModelConfig(
        name="giovani_gbdt_lgbm", params={"num_boost_round": 500, "early_stopping_rounds": 5}
    )
    config = DataConfig(raw_dir=str(raw))
    train_experiment(
        ExperimentConfig(name="exp", model=model.name, seeds=(0, 1)),
        model,
        data_config=config,
        folds=build_folds(GROUPS, 3, seed=0, holdout_years=(2023, 2025)),
        groups=GROUPS,
        load_bundle=lambda: bundle,
        runs_root=str(tmp_path),
    )
    runs = seed_runs("exp", tmp_path)
    assert len(runs) == 2
    final = final_config(runs[0])
    assert final.params["num_boost_round"] < 500
    predictions = predict_experiment("exp", config, runs_root=tmp_path, stations=TEST_STATIONS)
    test = load_prediction_bundle(raw, TEST_STATIONS)
    assert len(predictions) == len(test.daily) and predictions["dh"].between(0, 24).all()
    joined = predict_experiment("exp+exp", config, runs_root=tmp_path, stations=TEST_STATIONS)
    assert np.allclose(joined["dh"], predictions["dh"])  # same runs twice: same mean


def test_prediction_bundle_refuses_unknown_stations(raw: Path) -> None:
    """Only stations listed in test/stations.csv can be read."""
    with pytest.raises(ValueError, match="not in"):
        load_prediction_bundle(raw, ["00000000"])


def submission_rows() -> pd.DataFrame:
    """Two station-days of predictions.

    Returns:
        ``station_id``, ``date``, ``dh``.
    """
    return pd.DataFrame(
        {"station_id": ["s1", "s2"], "date": pd.to_datetime(["2024-01-01", "2026-12-07"]),
         "dh": [3.0, 5.5]}
    )  # fmt: skip


def test_valid_submission_is_written_in_sample_order(tmp_path: Path) -> None:
    """The written ids follow the sample order and every check passes."""
    sample = pd.DataFrame({"id": ["s2_2026-12-07", "s1_2024-01-01"], "dh": [7.0, 7.0]})
    path = write_submission(build_submission(submission_rows()), sample, tmp_path / "sub.csv")
    written = pd.read_csv(path, dtype={"id": str})
    assert written["id"].tolist() == ["s2_2026-12-07", "s1_2024-01-01"]
    check = validate_submission(written, sample)
    assert check.ok and check.n_rows == 2 and check.mean_dh == pytest.approx(4.25)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.assign(dh=[np.nan, 1.0]), "missing"),
        (lambda f: f.assign(dh=[25.0, 1.0]), "outside"),
        (lambda f: f.assign(id=["s1_2024-01-01", "s9_2024-01-01"]), "missing"),
        (lambda f: f.iloc[:1], "rows"),
        (lambda f: f.rename(columns={"dh": "pred"}), "columns"),
    ],
)
def test_invalid_submissions_are_caught(change: object, message: str) -> None:
    """Missing values, out-of-range values, wrong ids, rows or columns are all reported."""
    sample = pd.DataFrame({"id": ["s1_2024-01-01", "s2_2026-12-07"], "dh": [7.0, 7.0]})
    check = validate_submission(change(build_submission(submission_rows())), sample)
    assert not check.ok and any(message in problem for problem in check.problems)


def test_seed_average_keeps_common_days() -> None:
    """The mean of the seeds is taken on the days every seed predicted."""
    keys = {"station_id": ["a", "a"], "date": pd.to_datetime(["2020-01-01", "2020-01-02"])}
    one = pd.DataFrame({**keys, "dh_true": [1.0, 2.0], "dh_pred": [1.0, 3.0], "flagged": False})
    two = one.assign(dh_pred=[3.0, 5.0]).iloc[:1]
    mean = average_seed_predictions([one, two])
    assert mean["dh_pred"].tolist() == [2.0] and mean["dh_true"].tolist() == [1.0]


def test_thread_limit_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """LEAFWET_NUM_THREADS sets the CPU threads without touching the configuration."""
    from leafwet.utils import threads

    monkeypatch.setenv(threads.THREADS_ENV_VARIABLE, "3")
    threads.default_num_threads.cache_clear()
    assert threads.default_num_threads() == 3 and threads.env_num_threads() == 3
    monkeypatch.setenv(threads.THREADS_ENV_VARIABLE, "zero")
    threads.default_num_threads.cache_clear()
    assert threads.env_num_threads() is None and threads.default_num_threads() >= 1
    threads.default_num_threads.cache_clear()
