"""Tests of Dhruv's multi-scale FiLM-SE TCN + BiGRU hybrid model."""

from pathlib import Path

import numpy as np
import pytest

from leafwet.config import load_experiment_config, load_model_config
from leafwet.data.bundle import DataBundle
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.models.registry import available_models, get_model_class
from leafwet.training.checkpoint import Checkpointer
from leafwet.utils.seeding import seed_everything
from tests.synthetic import write_station_folder

STATIONS = ["12232002", "33550003", "45234009", "34154004"]
"""Synthetic training stations."""

PARAMS = {
    "history_hours": 24,
    "future_hours": 6,
    "hidden_channels": 16,
    "cond_dim": 16,
    "daily_hidden_dim": 16,
    "bigru_hidden": 12,
    "kernel_size": 3,
    "dilations": [1, 2],
    "dropout": 0.1,
    "lr_warmup_epochs": 1,
    "lr_t_max": 4,
    "max_epochs": 4,
    "patience": 2,
    "batch_size": 32,
    "device": "cpu",
}
"""Compact parameters for fast unit tests."""


@pytest.fixture(scope="module")
def bundles(tmp_path_factory: pytest.TempPathFactory) -> tuple[DataBundle, DataBundle]:
    """Build synthetic train (3 stations) and valid (1 station) bundles."""
    raw = tmp_path_factory.mktemp("raw")
    write_station_folder(raw / TRAIN_SUBDIR, STATIONS, [2022, 2023], days_per_year=10)
    bundle = load_train_bundle(raw)
    return bundle.filter(stations=STATIONS[:3]), bundle.filter(stations=STATIONS[3:])


def _fit_hybrid(bundles: tuple[DataBundle, DataBundle], work_dir: Path | None) -> object:
    """Fit ``dhruv_tcn_hybrid`` deterministically."""
    model_class = get_model_class("dhruv_tcn_hybrid")
    seed_everything(0)
    return model_class(PARAMS, seed=0).fit(bundles[0], bundles[1], work_dir=work_dir)


def test_model_is_registered_and_configs_load() -> None:
    """Model module is discoverable and all hybrid experiment configs validate."""
    assert "dhruv_tcn_hybrid" in available_models()
    base = load_model_config("dhruv_tcn_hybrid")
    assert base.name == "dhruv_tcn_hybrid"
    for exp_name in (
        "dhruv_tcn_hybrid_st_v1",
        "dhruv_tcn_hybrid_spatial_v1",
        "dhruv_tcn_hybrid_st_3seed",
    ):
        exp = load_experiment_config(exp_name)
        loaded = load_model_config(exp.model, overrides=exp.overrides)
        assert loaded.name == "dhruv_tcn_hybrid"


def test_predicts_finite_bounded_values(
    bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """Predictions are finite, inside [0, 24], and report 1-based best_epoch."""
    model = _fit_hybrid(bundles, tmp_path)
    predictions = model.predict(bundles[1])
    assert predictions.shape == (len(bundles[1].daily),)
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0.0) & (predictions <= 24.0)).all()
    info = model.fit_info()
    assert 1 <= info["best_epoch"] <= info["epochs_run"] <= PARAMS["max_epochs"]


def test_best_checkpoint_restored(
    bundles: tuple[DataBundle, DataBundle], tmp_path: Path
) -> None:
    """Fitted network weights match ``best.pt`` restored from disk."""
    model = _fit_hybrid(bundles, tmp_path)
    best = Checkpointer(tmp_path).load_best()["model"]
    for name, tensor in model.net_.state_dict().items():
        assert (tensor == best[name]).all()


def test_training_is_reproducible(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Identical seeds yield bit-identical predictions."""
    first = _fit_hybrid(bundles, None).predict(bundles[1])
    second = _fit_hybrid(bundles, None).predict(bundles[1])
    assert np.array_equal(first, second)


def test_final_model_without_validation(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Without validation data, training runs all ``max_epochs``."""
    model_class = get_model_class("dhruv_tcn_hybrid")
    seed_everything(0)
    model = model_class(PARAMS, seed=0).fit(bundles[0])
    assert model.fit_info()["epochs_run"] == PARAMS["max_epochs"]


def test_cost_info_reports_positive_counts(bundles: tuple[DataBundle, DataBundle]) -> None:
    """Parameter count and forward FLOPs are positive integers."""
    model = _fit_hybrid(bundles, None)
    cost = model.cost_info()
    assert int(cost["n_parameters"]) > 0
    assert int(cost["flops_per_sample"]) > 0


def test_past_and_future_windows_respect_calendar_gaps(tmp_path: Path) -> None:
    """Missing dates leave both past and future slots absent across gaps (DEC-012)."""
    write_station_folder(tmp_path / TRAIN_SUBDIR, STATIONS[:2], [2021, 2023], days_per_year=5)
    bundle = load_train_bundle(tmp_path)
    model = get_model_class("dhruv_tcn_hybrid")(PARAMS, seed=0)
    _, _, _, present, feat_names, *_ = model._raw_arrays(bundle)
    daily = bundle.daily.reset_index(drop=True)

    jan1_2023 = daily.index[
        (daily["station_id"] == STATIONS[0]) & (daily["date"] == "2023-01-01")
    ][0]
    hist_end = PARAMS["history_hours"]
    target_end = hist_end + 24
    # 2022 is missing: past slots stay absent while 2023-01-02 future slots are present.
    assert not present[jan1_2023, :hist_end].any()
    assert present[jan1_2023, target_end:].all()

    dec31_2021 = daily.index[
        (daily["station_id"] == STATIONS[0]) & (daily["date"] == "2021-12-31")
    ][0]
    # 2022-01-01 is missing, so future D+1 slots after 2021-12-31 must remain absent.
    assert not present[dec31_2021, target_end:].any()
    assert "phys_rh_excess_90" in feat_names
