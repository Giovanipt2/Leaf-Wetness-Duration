"""Tests of the code-kit model (DEC-064): specification, contributions, folder reader, LightGBM."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leafwet.config import load_model_config
from leafwet.kit import (
    ENSEMBLE_MAP,
    GBDT_MEMBER,
    GBDT_ONLY_MAP,
    PHYSICS_OFF_FEATURES,
    SEQUENCE_MEMBER,
    TCN_FAMILY,
    TCN_MEMBER,
    KitModel,
    KitSpec,
    MemberRun,
    load_kit_spec,
    member_flags,
    member_params,
    read_folder_bundle,
    write_kit_spec,
)
from tests.synthetic import write_station_folder

TRAIN_STATIONS = ["12232002", "33550003", "45234009", "34154004"]
"""Real training-station ids (they are in configs/stations_climate.yaml)."""

TEST_STATIONS = ["44026001"]
"""Station playing the test role (as in the kit's sample/)."""

IDENTITY_MAP = {"centres": [0.0, 24.0], "values": [0.0, 24.0]}
"""Median map that changes nothing."""

DATA = {"regime": "indicator", "drop_flagged": True}
"""Data options of the members."""


def lgbm_run(seed: int) -> MemberRun:
    """A tiny LightGBM seed run (5 trees)."""
    params = load_model_config("giovani_gbdt_lgbm", overrides={"params": {"num_boost_round": 5}})
    return MemberRun("giovani_gbdt_lgbm", seed, dict(params.params), DATA, f"run_{seed}")


def lgbm_spec() -> KitSpec:
    """Specification with a LightGBM member of two seeds."""
    return KitSpec(
        members={GBDT_MEMBER: [lgbm_run(0), lgbm_run(1)]},
        weights={GBDT_MEMBER: 1.0},
        maps={ENSEMBLE_MAP: IDENTITY_MAP, GBDT_ONLY_MAP: IDENTITY_MAP},
    )


def test_spec_round_trip(tmp_path: Path) -> None:
    """A written specification reads back identical."""
    spec = lgbm_spec()
    assert load_kit_spec(write_kit_spec(spec, tmp_path / "spec.json")) == spec


def test_spec_needs_a_weight_per_member(tmp_path: Path) -> None:
    """A member without weight is refused."""
    spec = KitSpec({GBDT_MEMBER: [lgbm_run(0)]}, {}, {ENSEMBLE_MAP: IDENTITY_MAP})
    with pytest.raises(ValueError, match="weight"):
        load_kit_spec(write_kit_spec(spec, tmp_path / "spec.json"))


def test_member_params_physics_switch() -> None:
    """Physics off removes the LightGBM physics blocks and the GRU physics channels only."""
    params = {"features": {"physics": True, "lag_days": 2}, "learning_rate": 0.1}
    assert member_params(GBDT_MEMBER, params, physics=True) == params
    off = member_params(GBDT_MEMBER, params, physics=False)
    assert off["features"] == {"lag_days": 2, **PHYSICS_OFF_FEATURES}
    assert params["features"]["physics"] is True  # the saved parameters are not modified
    assert member_params(SEQUENCE_MEMBER, {}, physics=False) == {"physics_channels": False}


def test_read_folder_bundle(tmp_path: Path) -> None:
    """The unguarded reader returns sorted daily and hourly rows of every station file."""
    folder = write_station_folder(tmp_path / "train", TRAIN_STATIONS, [2022], 5)
    bundle = read_folder_bundle(folder)
    assert sorted(bundle.daily["station_id"].unique()) == sorted(TRAIN_STATIONS)
    assert len(bundle.hourly) == 24 * len(bundle.daily)
    assert bundle.daily.equals(bundle.daily.sort_values(["station_id", "date"]))


def test_lightgbm_kit_fits_and_predicts(tmp_path: Path) -> None:
    """LightGBM member (in its child process): one valid prediction per test station-day."""
    train = write_station_folder(tmp_path / "train", TRAIN_STATIONS, [2021, 2022], 20)
    test = write_station_folder(tmp_path / "test", TEST_STATIONS, [2023], 20)
    predictions = KitModel(lgbm_spec()).fit(train).predict(test)
    expected = pd.read_csv(test / "daily" / f"{TEST_STATIONS[0]}.csv")
    assert list(predictions.columns) == ["station_id", "date", "dh"]
    assert predictions["date"].tolist() == expected["date_j"].tolist()
    assert np.isfinite(predictions["dh"]).all() and predictions["dh"].between(0, 24).all()
    unmapped = KitModel(lgbm_spec(), median_map=False).fit(train).predict(test)
    np.testing.assert_allclose(unmapped["dh"], predictions["dh"])


def test_member_flags_physics_switch() -> None:
    """Physics off turns off the TCN's physics switches only; saved flags are not modified."""
    flags = {"hourly_physics": True, "engineered_context": True, "daily_context": True}
    assert member_flags(TCN_MEMBER, flags, physics=True) == flags
    for member in TCN_FAMILY:
        off = member_flags(member, flags, physics=False)
        assert off == {"hourly_physics": False, "engineered_context": False, "daily_context": True}
    assert flags["hourly_physics"] is True
    assert member_flags(SEQUENCE_MEMBER, flags, physics=False) == flags


def test_hourly_switch_removes_every_hourly_member() -> None:
    """hourly_sequence_model off keeps only LightGBM, whatever the hourly members are."""
    run = lgbm_run(0)
    spec = KitSpec(
        members={SEQUENCE_MEMBER: [run], TCN_MEMBER: [run], GBDT_MEMBER: [run]},
        weights={SEQUENCE_MEMBER: 0.5, TCN_MEMBER: 0.3, GBDT_MEMBER: 0.2},
        maps={ENSEMBLE_MAP: IDENTITY_MAP, GBDT_ONLY_MAP: IDENTITY_MAP},
    )
    assert KitModel(spec).active_members() == [SEQUENCE_MEMBER, TCN_MEMBER, GBDT_MEMBER]
    assert KitModel(spec, hourly_sequence_model=False).active_members() == [GBDT_MEMBER]
