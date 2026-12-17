"""End-to-end test of the code-kit ensemble (GRU + LightGBM) and its ablations (PyTorch, CPU)."""

from pathlib import Path

import numpy as np
import pytest

from leafwet.config import load_model_config
from leafwet.kit import (
    ENSEMBLE_MAP,
    GBDT_MEMBER,
    GBDT_ONLY_MAP,
    SEQUENCE_MEMBER,
    KitModel,
    KitSpec,
    MemberRun,
)
from tests.synthetic import write_station_folder

TRAIN_STATIONS = ["12232002", "33550003", "45234009", "34154004"]
"""Real training-station ids (in configs/stations_climate.yaml)."""

DATA = {"regime": "indicator", "drop_flagged": True}
"""Data options of the members."""

SHRINK_MAP = {"centres": [0.0, 24.0], "values": [1.0, 20.0]}
"""A map that visibly changes the predictions."""


def make_spec() -> KitSpec:
    """Tiny GRU (1 epoch) and LightGBM (5 trees) members, weights 0.8 / 0.2."""
    gru = load_model_config(
        "giovani_seq_gru",
        overrides={"params": {"hidden_size": 8, "max_epochs": 1, "batch_size": 32,
                              "window_hours": 24, "device": "cpu", "context": "basic"}},
    )  # fmt: skip
    lgbm = load_model_config("giovani_gbdt_lgbm", overrides={"params": {"num_boost_round": 5}})
    return KitSpec(
        members={
            SEQUENCE_MEMBER: [MemberRun("giovani_seq_gru", 0, dict(gru.params), DATA)],
            GBDT_MEMBER: [MemberRun("giovani_gbdt_lgbm", 0, dict(lgbm.params), DATA)],
        },
        weights={SEQUENCE_MEMBER: 0.8, GBDT_MEMBER: 0.2},
        maps={ENSEMBLE_MAP: SHRINK_MAP, GBDT_ONLY_MAP: SHRINK_MAP},
    )


@pytest.mark.parametrize(
    "switches",
    [{}, {"hourly_sequence_model": False}, {"physics_features": False}, {"median_map": False}],
)
def test_kit_ensemble_and_ablations(tmp_path: Path, switches: dict) -> None:
    """The full model and each ablation give one valid prediction per test station-day."""
    train = write_station_folder(tmp_path / "train", TRAIN_STATIONS, [2022], 12)
    test = write_station_folder(tmp_path / "test", ["44026001"], [2023], 12)
    model = KitModel(make_spec(), **switches).fit(train)
    predictions = model.predict(test)
    assert len(predictions) == 13 and np.isfinite(predictions["dh"]).all()
    if switches.get("median_map", True):
        assert predictions["dh"].between(1.0, 20.0).all()
    assert (SEQUENCE_MEMBER in model.models_) == switches.get("hourly_sequence_model", True)


def test_repeated_fits_are_identical(tmp_path: Path) -> None:
    """Same seed, same data: two fits of the GRU member give the same predictions (CPU)."""
    from leafwet.kit import fit_member, predict_member

    train = write_station_folder(tmp_path / "train", TRAIN_STATIONS, [2022], 12)
    test = write_station_folder(tmp_path / "test", ["44026001"], [2023], 12)
    runs = make_spec().members[SEQUENCE_MEMBER]
    first = predict_member(runs, fit_member(SEQUENCE_MEMBER, runs, train, True), test)
    second = predict_member(runs, fit_member(SEQUENCE_MEMBER, runs, train, True), test)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("physics", [True, False])
def test_kit_with_a_tcn_member(tmp_path: Path, physics: bool) -> None:
    """A TCN member (final-fit parameters, saved flags) trains and predicts inside the kit."""
    from leafwet.kit import TCN_MEMBER

    tcn = load_model_config(
        "dhruv_tcn",
        overrides={"params": {"hidden_channels": 16, "cond_dim": 8, "daily_hidden_dim": 16,
                              "dilations": [1, 2], "max_epochs": 1, "batch_size": 32,
                              "device": "cpu"}},
    )  # fmt: skip
    params = {**tcn.params, "cv_max_epochs": 60}
    spec = make_spec()
    spec.members[TCN_MEMBER] = [MemberRun("dhruv_tcn", 0, params, DATA, "", dict(tcn.flags))]
    spec.weights.update({SEQUENCE_MEMBER: 0.4, TCN_MEMBER: 0.4, GBDT_MEMBER: 0.2})
    train = write_station_folder(tmp_path / "train", TRAIN_STATIONS, [2022], 12)
    test = write_station_folder(tmp_path / "test", ["44026001"], [2023], 12)
    predictions = KitModel(spec, physics_features=physics).fit(train).predict(test)
    assert len(predictions) == 13 and np.isfinite(predictions["dh"]).all()


NETWORKS = {"tcn": "dhruv_tcn", "tft": "yanis_tft", "tcn_bigru": "dhruv_tcn_hybrid"}
"""Members of the selected ensemble → model."""

SMALL = {
    "hidden_channels": 16, "cond_dim": 8, "daily_hidden_dim": 16, "max_epochs": 1,
    "batch_size": 32, "device": "cpu",
}  # fmt: skip
"""Small, fast network settings."""


@pytest.mark.parametrize(
    "switches",
    [{}, {"attention_model": False}, {"recurrent_model": False}, {"physics_features": False}],
)
def test_selected_ensemble_and_ablations(tmp_path: Path, switches: dict) -> None:
    """TCN, TFT and TCN-BiGRU: the prediction is the rescaled average of the active members."""
    members = {}
    for name, model in NETWORKS.items():
        config = load_model_config(model, overrides={"params": SMALL})
        params = {**config.params, "cv_max_epochs": 60}
        members[name] = [MemberRun(model, 0, params, DATA, "", dict(config.flags))]
    spec = KitSpec(members, {"tcn": 0.2, "tft": 0.55, "tcn_bigru": 0.25}, {})
    train = write_station_folder(tmp_path / "train", TRAIN_STATIONS, [2022], 12)
    test = write_station_folder(tmp_path / "test", ["44026001"], [2023], 12)
    model = KitModel(spec, **switches).fit(train)
    off = {"attention_model": "tft", "recurrent_model": "tcn_bigru"}
    active = [name for name in NETWORKS if name not in {off.get(switch) for switch in switches}]
    assert list(model.models_) == active
    weights = np.array([spec.weights[name] for name in active])
    parts = np.array([model._member_prediction(name, test) for name in active])
    predictions = model.predict(test)
    assert len(predictions) == 13
    np.testing.assert_allclose(predictions["dh"], weights @ parts / weights.sum(), atol=1e-6)
