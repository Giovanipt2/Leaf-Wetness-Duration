"""Tests of the common folds (assignment, views, file round trip)."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leafwet.config import load_data_config
from leafwet.data.climate import OUTSIDE_GROUP, load_station_groups
from leafwet.data.constants import TRAIN_SUBDIR
from leafwet.data.loaders import load_train_bundle
from leafwet.data.splits import (
    SPATIAL,
    SPATIOTEMPORAL,
    Folds,
    build_folds,
    folds_to_yaml,
    iter_folds,
    load_folds,
    make_folds,
    save_folds,
    split_bundle,
    subsample_training_stations,
)
from leafwet.utils.paths import resolve_repo_path
from tests.synthetic import write_station_folder

N_FOLDS = 5
"""Number of folds used in the tests."""

STATIONS = ["12232002", "33550003", "45234009", "34154004", "49249001", "44026001"]
"""Real training-station identifiers used by the synthetic data."""

YEARS = [2022, 2023, 2025]
"""Training years with one hold-out year (2023) and 2025."""


@pytest.fixture(scope="module")
def groups() -> dict[str, str]:
    """Climate groups of the 39 real training stations.

    Returns:
        Station → group.
    """
    return load_station_groups()


@pytest.fixture
def small_folds() -> Folds:
    """Folds over the six synthetic stations (3 folds, hold-out 2023 and 2025).

    Returns:
        The folds.
    """
    small_groups = {s: g for s, g in zip(STATIONS, ["8", "4", "3", "8", "4", "4"], strict=True)}
    return build_folds(small_groups, n_folds=3, seed=0, holdout_years=(2023, 2025))


def test_each_station_is_in_exactly_one_fold(groups: dict[str, str]) -> None:
    """Every station gets one fold and every fold is used."""
    assignment = make_folds(groups, N_FOLDS, seed=0)
    assert set(assignment) == set(groups)
    assert set(assignment.values()) == set(range(N_FOLDS))


def test_folds_are_balanced(groups: dict[str, str]) -> None:
    """Fold sizes differ by at most one and each group is spread over as many folds as possible."""
    assignment = make_folds(groups, N_FOLDS, seed=0)
    sizes = Counter(assignment.values())
    assert max(sizes.values()) - min(sizes.values()) <= 1
    for group in set(groups.values()):
        members = [s for s, g in groups.items() if g == group]
        folds_used = {assignment[s] for s in members}
        assert len(folds_used) == min(len(members), N_FOLDS), group


def test_outside_stations_are_never_alone(groups: dict[str, str]) -> None:
    """Each fold holding an outside station also holds mainland stations of test types."""
    assignment = make_folds(groups, N_FOLDS, seed=0)
    for fold in range(N_FOLDS):
        members = [s for s, k in assignment.items() if k == fold]
        assert any(groups[s] != OUTSIDE_GROUP for s in members)


def test_assignment_is_deterministic(groups: dict[str, str]) -> None:
    """Same seed, same folds; another seed, other folds."""
    assert make_folds(groups, N_FOLDS, seed=0) == make_folds(groups, N_FOLDS, seed=0)
    assert make_folds(groups, N_FOLDS, seed=0) != make_folds(groups, N_FOLDS, seed=1)


@pytest.mark.parametrize("n_folds", [1, 40])
def test_invalid_number_of_folds_raises(groups: dict[str, str], n_folds: int) -> None:
    """Fewer than 2 folds or more folds than stations is refused."""
    with pytest.raises(ValueError, match="n_folds"):
        make_folds(groups, n_folds, seed=0)


def test_fold_without_test_climate_raises() -> None:
    """A fold made only of outside stations is refused."""
    only_outside = {"a": OUTSIDE_GROUP, "b": OUTSIDE_GROUP, "c": "8"}
    with pytest.raises(ValueError, match="no station of a test climate type"):
        make_folds(only_outside, n_folds=3, seed=0)


def test_committed_folds_match_their_sources() -> None:
    """configs/folds.yaml is exactly what make-folds produces from the committed inputs."""
    config = load_data_config()
    expected = build_folds(
        load_station_groups(), config.n_folds, config.fold_seed, config.holdout_years
    )
    committed = resolve_repo_path("configs/folds.yaml").read_text(encoding="utf-8")
    assert committed == folds_to_yaml(expected)
    assert load_folds() == expected


def test_file_round_trip_and_hand_edit_detection(small_folds: Folds, tmp_path: Path) -> None:
    """Saved folds load back identically; a hand edit breaks the fingerprint check."""
    path = save_folds(small_folds, tmp_path / "folds.yaml")
    assert load_folds(path) == small_folds
    text = path.read_text(encoding="utf-8").replace("fold: 0", "fold: 1", 1)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_folds(path)


def frame_for(stations: list[str], years: list[int]) -> pd.DataFrame:
    """Build a daily frame with three days per station and year.

    Args:
        stations: Station identifiers.
        years: Years.

    Returns:
        Frame with ``station_id`` and ``date``.
    """
    rows = [
        (station, pd.Timestamp(f"{year}-03-0{day}"))
        for station in stations
        for year in years
        for day in (1, 2, 3)
    ]
    return pd.DataFrame(rows, columns=["station_id", "date"])


def test_spatial_view_keeps_whole_stations_on_one_side(small_folds: Folds) -> None:
    """Validation stations partition the stations; no station is on both sides of a fold."""
    frame = frame_for(STATIONS, YEARS)
    seen_valid: list[str] = []
    for _, train_idx, valid_idx in iter_folds(frame, small_folds, SPATIAL):
        train_st = set(frame.iloc[train_idx]["station_id"])
        valid_st = set(frame.iloc[valid_idx]["station_id"])
        assert not train_st & valid_st
        assert len(train_idx) + len(valid_idx) == len(frame)
        seen_valid.extend(valid_st)
    assert sorted(seen_valid) == sorted(STATIONS)


def test_spatiotemporal_view_separates_years(small_folds: Folds) -> None:
    """Validation uses only hold-out years and training never sees them."""
    frame = frame_for(STATIONS, YEARS)
    for _, train_idx, valid_idx in iter_folds(frame, small_folds, SPATIOTEMPORAL):
        assert set(frame.iloc[valid_idx]["date"].dt.year) <= {2023, 2025}
        assert set(frame.iloc[train_idx]["date"].dt.year) == {2022}
        train_st = set(frame.iloc[train_idx]["station_id"])
        assert not train_st & set(frame.iloc[valid_idx]["station_id"])


def test_unknown_station_or_view_raises(small_folds: Folds) -> None:
    """Rows of a station outside the folds, or an unknown view, are refused."""
    with pytest.raises(ValueError, match="not in the folds"):
        next(iter_folds(frame_for(["84007004"], [2022]), small_folds))
    with pytest.raises(ValueError, match="view"):
        next(iter_folds(frame_for(STATIONS, [2022]), small_folds, "random"))


def test_reduced_training_stations_keep_the_validation_fold(small_folds: Folds) -> None:
    """The reduced-station subset is deterministic, stratified and disjoint from validation."""
    for fold in range(small_folds.n_folds):
        full = subsample_training_stations(small_folds, fold)
        reduced = subsample_training_stations(small_folds, fold, 0.25)
        assert reduced == subsample_training_stations(small_folds, fold, 0.25)
        assert set(reduced) <= set(full)
        assert reduced and len(reduced) < len(full)
        assert set(reduced).isdisjoint(small_folds.validation_stations(fold))
        groups = {small_folds.groups[station] for station in full}
        assert {small_folds.groups[station] for station in reduced} == groups


@pytest.mark.parametrize("fraction", [0.0, -0.2, 1.5])
def test_invalid_reduced_fraction_is_refused(small_folds: Folds, fraction: float) -> None:
    """A fraction outside (0, 1] raises."""
    with pytest.raises(ValueError, match="fraction"):
        subsample_training_stations(small_folds, 0, fraction)


@pytest.mark.parametrize("view", [SPATIAL, SPATIOTEMPORAL])
def test_split_bundle_matches_iter_folds(small_folds: Folds, tmp_path: Path, view: str) -> None:
    """Bundle splitting selects the same daily rows as the index-based split."""
    write_station_folder(tmp_path / TRAIN_SUBDIR, STATIONS, YEARS)
    bundle = load_train_bundle(tmp_path)
    for fold, train_idx, valid_idx in iter_folds(bundle.daily, small_folds, view):
        train, valid = split_bundle(bundle, small_folds, fold, view)
        keys = ["station_id", "date"]
        expected_train = bundle.daily.iloc[train_idx][keys].reset_index(drop=True)
        expected_valid = bundle.daily.iloc[valid_idx][keys].reset_index(drop=True)
        pd.testing.assert_frame_equal(train.daily[keys], expected_train)
        pd.testing.assert_frame_equal(valid.daily[keys], expected_valid)
        assert np.array_equal(
            sorted(valid.hourly["station_id"].unique()), small_folds.validation_stations(fold)
        )
