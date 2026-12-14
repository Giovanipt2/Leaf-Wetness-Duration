"""Tests of the station climate groups."""

from pathlib import Path

import pytest

from leafwet.data.climate import OUTSIDE_GROUP, TEST_CLIMATE_GROUPS, load_station_groups


def test_committed_climate_file_covers_the_training_stations() -> None:
    """The generated file has the 39 training stations, 5 outside, no type 6, no test station."""
    from leafwet.data.constants import TEST_STATION_IDS

    groups = load_station_groups()
    assert len(groups) == 39
    assert sum(group == OUTSIDE_GROUP for group in groups.values()) == 5
    assert "6" not in groups.values()
    assert set(TEST_CLIMATE_GROUPS) <= set(groups.values())
    assert not set(groups) & TEST_STATION_IDS


def test_null_type_becomes_outside_and_types_become_strings(tmp_path: Path) -> None:
    """Null climate types map to the outside group, integers to their string."""
    path = tmp_path / "climate.yaml"
    path.write_text(
        "stations:\n  '1': {climate_type: 8}\n  '2': {climate_type: null}\n", encoding="utf-8"
    )
    assert load_station_groups(path) == {"1": "8", "2": OUTSIDE_GROUP}


@pytest.mark.parametrize(
    "text", ["stations: {}\n", "other: 1\n", "stations:\n  '1': {climate_type: 9}\n"]
)
def test_invalid_files_are_rejected(tmp_path: Path, text: str) -> None:
    """Empty, missing or out-of-range content raises ValueError."""
    path = tmp_path / "climate.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_station_groups(path)
