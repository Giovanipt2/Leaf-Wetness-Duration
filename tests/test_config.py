"""Tests of the configuration system (strict keys, strict overrides, stable hash)."""

from pathlib import Path

import pytest

from leafwet.config import (
    ConfigError,
    DataConfig,
    DataOptions,
    ExperimentConfig,
    ModelConfig,
    config_hash,
    from_dict,
    load_data_config,
    load_experiment_config,
    load_model_config,
    merge_strict,
    read_yaml,
    save_config,
)

MODEL_YAML = """\
name: toy
params:
  learning_rate: 0.1
  num_leaves: 31
flags:
  physics_features: true
"""
"""A small model configuration."""


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    """Write ``toy.yaml`` in a temporary models folder.

    Args:
        tmp_path: Temporary folder provided by pytest.

    Returns:
        The models folder.
    """
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "toy.yaml").write_text(MODEL_YAML, encoding="utf-8")
    return folder


def test_model_config_is_loaded_and_frozen(models_dir: Path) -> None:
    """Values are read into a frozen dataclass."""
    config = load_model_config("toy", models_dir=models_dir)
    assert config.params == {"learning_rate": 0.1, "num_leaves": 31}
    assert config.flags == {"physics_features": True}
    with pytest.raises(AttributeError):
        config.name = "other"  # type: ignore[misc]


def test_unknown_key_is_rejected() -> None:
    """A typo in a top-level key raises instead of being ignored."""
    with pytest.raises(ConfigError, match="unknown keys"):
        from_dict(ModelConfig, {"name": "toy", "parms": {}})


def test_missing_required_key_is_rejected() -> None:
    """A required key without default must be present."""
    with pytest.raises(ConfigError, match="missing key 'model'"):
        from_dict(ExperimentConfig, {"name": "exp"})


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"name": 3}, "'name' must be str"),
        ({"name": "toy", "flags": {"physics": "yes"}}, "'flags.physics' must be bool"),
        ({"name": "toy", "params": [1, 2]}, "'params' must be a mapping"),
    ],
)
def test_wrong_types_are_rejected(data: dict, message: str) -> None:
    """Values of the wrong type raise with the field name."""
    with pytest.raises(ConfigError, match=message):
        from_dict(ModelConfig, data)


def test_yaml_lists_become_tuples() -> None:
    """Seeds given as a YAML list are stored as a tuple of ints."""
    config = from_dict(ExperimentConfig, {"name": "e", "model": "toy", "seeds": [0, 1]})
    assert config.seeds == (0, 1)
    with pytest.raises(ConfigError, match=r"seeds\[1\]"):
        from_dict(ExperimentConfig, {"name": "e", "model": "toy", "seeds": [0, "1"]})


def test_experiment_reduced_station_fraction_defaults_to_all() -> None:
    """The reduced-station experiment is opt-in and accepts a float share."""
    default = from_dict(ExperimentConfig, {"name": "e", "model": "toy"})
    reduced = from_dict(
        ExperimentConfig, {"name": "e", "model": "toy", "train_station_fraction": 0.5}
    )
    assert default.train_station_fraction == 1.0
    assert reduced.train_station_fraction == 0.5


def test_override_changes_existing_nested_keys(models_dir: Path) -> None:
    """Overrides merge into nested mappings and keep the other values."""
    config = load_model_config(
        "toy", overrides={"params": {"learning_rate": 0.05}}, models_dir=models_dir
    )
    assert config.params == {"learning_rate": 0.05, "num_leaves": 31}


def test_override_of_unknown_key_is_rejected(models_dir: Path) -> None:
    """An override can only change keys that already exist."""
    with pytest.raises(ConfigError, match="params.learnig_rate"):
        load_model_config(
            "toy", overrides={"params": {"learnig_rate": 0.05}}, models_dir=models_dir
        )


def test_override_can_target_a_key_omitted_in_the_file(tmp_path: Path) -> None:
    """A field left to its default in the YAML can still be overridden."""
    (tmp_path / "bare.yaml").write_text("name: bare\n", encoding="utf-8")
    config = load_model_config("bare", overrides={"flags": {}}, models_dir=tmp_path)
    assert config.flags == {}


def test_merge_strict_does_not_modify_inputs() -> None:
    """The merge returns a new dictionary."""
    base = {"a": {"b": 1}}
    merged = merge_strict(base, {"a": {"b": 2}})
    assert base == {"a": {"b": 1}} and merged == {"a": {"b": 2}}


def test_name_must_match_file_name(tmp_path: Path) -> None:
    """A model file whose name differs from its file name is refused."""
    (tmp_path / "toy.yaml").write_text("name: other\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must equal the file name"):
        load_model_config("toy", models_dir=tmp_path)


def test_experiment_config_round_trip(tmp_path: Path) -> None:
    """An experiment file is loaded with its overrides."""
    text = (
        "name: internal\nmodel: toy\nseeds: [0, 1, 2]\noverrides:\n  params:\n    num_leaves: 15\n"
    )
    (tmp_path / "internal.yaml").write_text(text, encoding="utf-8")
    config = load_experiment_config("internal", experiments_dir=tmp_path)
    assert config.seeds == (0, 1, 2)
    assert config.overrides == {"params": {"num_leaves": 15}}


def test_hash_ignores_key_order_and_detects_changes() -> None:
    """Same content gives the same hash; any value change gives another one."""
    first = ModelConfig(name="toy", params={"a": 1, "b": 2})
    same = ModelConfig(name="toy", params={"b": 2, "a": 1})
    changed = ModelConfig(name="toy", params={"a": 1, "b": 3})
    assert config_hash(first) == config_hash(same)
    assert config_hash(first) != config_hash(changed)
    assert len(config_hash(first)) == 12


def test_hash_depends_on_the_config_kind() -> None:
    """Two configuration kinds with identical values get different hashes."""
    assert config_hash(DataConfig()) != config_hash(DataConfig(raw_dir="other"))


def test_saved_config_loads_back_identically(models_dir: Path, tmp_path: Path) -> None:
    """``save_config`` writes YAML that loads back to the same configuration and hash."""
    config = load_model_config("toy", models_dir=models_dir)
    out = save_config(config, tmp_path / "run" / "config.yaml")
    reloaded = from_dict(ModelConfig, read_yaml(out))
    assert reloaded == config and config_hash(reloaded) == config_hash(config)


def test_committed_data_config_is_valid() -> None:
    """The repository's ``configs/data.yaml`` loads (from any working directory)."""
    assert load_data_config().raw_dir == "data/raw"


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    """A YAML file whose top level is not a mapping raises."""
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        read_yaml(path)


def test_model_data_section_defaults_and_partial_overrides(tmp_path: Path) -> None:
    """The ``data`` section defaults to the common contract and accepts partial overrides."""
    (tmp_path / "bare.yaml").write_text("name: bare\n", encoding="utf-8")
    config = load_model_config("bare", models_dir=tmp_path)
    assert config.data == DataOptions(regime="drop_pre", drop_flagged=True)
    (tmp_path / "partial.yaml").write_text(
        "name: partial\ndata:\n  regime: indicator\n", encoding="utf-8"
    )
    overridden = load_model_config(
        "partial", overrides={"data": {"drop_flagged": False}}, models_dir=tmp_path
    )
    assert overridden.data == DataOptions(regime="indicator", drop_flagged=False)
    omitted = load_model_config(
        "bare", overrides={"data": {"regime": "drop_2018"}}, models_dir=tmp_path
    )
    assert omitted.data.regime == "drop_2018" and omitted.data.drop_flagged


def test_model_data_section_is_strict(tmp_path: Path) -> None:
    """Unknown keys and wrong types inside ``data`` are refused."""
    (tmp_path / "typo.yaml").write_text("name: typo\ndata:\n  regim: x\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="regim"):
        load_model_config("typo", models_dir=tmp_path)
    with pytest.raises(ConfigError, match="drop_flagged"):
        from_dict(ModelConfig, {"name": "m", "data": {"drop_flagged": "yes"}})


def test_data_options_change_the_model_hash(models_dir: Path) -> None:
    """Two regimes give two run identities."""
    base = load_model_config("toy", models_dir=models_dir)
    other = load_model_config(
        "toy", overrides={"data": {"regime": "indicator"}}, models_dir=models_dir
    )
    assert config_hash(base) != config_hash(other)


def test_committed_data_rules_equal_the_defaults_and_the_eda() -> None:
    """data.yaml, the DataConfig defaults and the EDA constants describe the same rules."""
    from leafwet import eda

    config = load_data_config()
    assert config == DataConfig()
    assert (config.constant_run_days, config.zero_run_days) == (
        eda.CONSTANT_RUN_DAYS,
        eda.ZERO_RUN_DAYS,
    )
    assert config.rainy_day_min_rr == eda.RAINY_DAY_MIN_RR
    assert config.sum_mismatch_hours == eda.SUM_MISMATCH_HOURS
    for column, high in {**config.daily_max}.items():
        assert eda.DAILY_RANGES[column][1] == high
    for column, high in {**config.hourly_max}.items():
        assert eda.HOURLY_RANGES[column][1] == high
