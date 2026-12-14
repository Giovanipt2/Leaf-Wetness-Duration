"""Configuration: YAML files loaded into frozen dataclasses, strict keys, stable hash.

Three kinds of files live in ``configs/`` (PROJECT_DEFINITION §4):

* ``configs/data.yaml`` → :class:`DataConfig` (shared data settings);
* ``configs/models/<name>.yaml`` → :class:`ModelConfig` (one per model);
* ``configs/experiments/<name>.yaml`` → :class:`ExperimentConfig` (which model to run, seeds,
  and overrides applied to the model config).

Rules kept on purpose (DEC-020): unknown or missing keys raise :class:`ConfigError` (a typo never
passes silently); overrides may only change keys that already exist; :func:`config_hash` gives
the same short hash for the same content, whatever the key order in the YAML file.

Example:
    ::

        experiment = load_experiment_config("internal")
        model = load_model_config(experiment.model, overrides=experiment.overrides)
        print(model.params, config_hash(model))
"""

import hashlib
import json
import os
import typing
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from leafwet.utils.io import atomic_write_text
from leafwet.utils.paths import resolve_repo_path

CONFIG_DIR = Path("configs")
"""Folder of every configuration file (relative to the repository root)."""

DATA_CONFIG_PATH = CONFIG_DIR / "data.yaml"
"""Shared data configuration."""

MODELS_DIR = CONFIG_DIR / "models"
"""One YAML file per model, named after the model."""

EXPERIMENTS_DIR = CONFIG_DIR / "experiments"
"""One YAML file per experiment, named after the experiment."""

YAML_SUFFIX = ".yaml"
"""Extension of configuration files."""

HASH_LENGTH = 12
"""Number of hexadecimal characters kept from the SHA-256 of a configuration."""


class ConfigError(ValueError):
    """Raised for an invalid configuration file or override."""


@dataclass(frozen=True)
class DataConfig:
    """Shared data settings (``configs/data.yaml``); EDA decisions are added here later.

    Attributes:
        raw_dir: Folder of the competition files, relative to the repository root.
        n_folds: Number of common cross-validation folds (``lw make-folds``).
        fold_seed: Seed of the station shuffle inside each climate group.
        holdout_years: Years held out by the spatio-temporal validation view.
    """

    raw_dir: str = "data/raw"
    n_folds: int = 5
    fold_seed: int = 0
    holdout_years: tuple[int, ...] = (2023, 2025)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration of one model (``configs/models/<name>.yaml``).

    Attributes:
        name: Registered model name; must equal the file name without extension.
        params: Model hyperparameters (model-specific; treat as read-only).
        flags: Boolean switches of candidate contributions, True when enabled.
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    flags: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration of one experiment (``configs/experiments/<name>.yaml``).

    Attributes:
        name: Experiment name; must equal the file name without extension.
        model: Name of the model config to run (``configs/models/<model>.yaml``).
        seeds: Seeds to run, one run folder per seed.
        view: Validation view, ``"spatial"`` (primary) or ``"spatiotemporal"``.
        overrides: Values merged into the model config (only existing keys may change).
    """

    name: str
    model: str
    seeds: tuple[int, ...] = (0,)
    view: str = "spatial"
    overrides: dict[str, Any] = field(default_factory=dict)


def merge_strict(base: Mapping[str, Any], override: Mapping[str, Any], where: str = "") -> dict:
    """Merge ``override`` into ``base``; nested mappings are merged, other values replaced.

    Args:
        base: Original values.
        override: New values; every key must already exist in ``base``.
        where: Dotted path of the current level, for error messages.

    Returns:
        A new merged dictionary (inputs are not modified).

    Raises:
        ConfigError: If ``override`` has a key that ``base`` does not have.
    """
    merged = dict(base)
    for key, value in override.items():
        path = f"{where}.{key}" if where else key
        if key not in base:
            raise ConfigError(f"override '{path}' does not exist in the base configuration")
        if isinstance(base[key], Mapping) and isinstance(value, Mapping):
            merged[key] = merge_strict(base[key], value, path)
        else:
            merged[key] = value
    return merged


def _check_type(value: Any, expected: Any, path: str) -> Any:
    """Check (and lightly convert) one value against a field annotation.

    Supported annotations: ``str``, ``int``, ``float``, ``bool``, ``Any``,
    ``dict[str, X]`` and ``tuple[X, ...]`` (YAML lists become tuples).

    Args:
        value: Value read from YAML.
        expected: Field annotation.
        path: Name of the field, for error messages.

    Returns:
        The value, converted when needed (list → tuple, int → float).

    Raises:
        ConfigError: If the value does not have the expected type.
    """
    if expected is Any:
        return value
    origin = typing.get_origin(expected)
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ConfigError(f"'{path}' must be a mapping, got {type(value).__name__}")
        _, value_type = typing.get_args(expected)
        return {
            str(key): _check_type(item, value_type, f"{path}.{key}") for key, item in value.items()
        }
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise ConfigError(f"'{path}' must be a list, got {type(value).__name__}")
        item_type = typing.get_args(expected)[0]
        return tuple(_check_type(item, item_type, f"{path}[{i}]") for i, item in enumerate(value))
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if expected in (int, float) and isinstance(value, bool):
        raise ConfigError(f"'{path}' must be {expected.__name__}, got bool")
    if not isinstance(value, expected):
        raise ConfigError(
            f"'{path}' must be {expected.__name__}, got {type(value).__name__} ({value!r})"
        )
    return value


def from_dict[ConfigT](cls: type[ConfigT], data: Mapping[str, Any]) -> ConfigT:
    """Build a configuration dataclass from a mapping, refusing unknown and missing keys.

    Args:
        cls: Frozen dataclass to build.
        data: Values, e.g. read from YAML.

    Returns:
        The configuration instance.

    Raises:
        ConfigError: If a key is unknown, a required key is missing or a value has a wrong type.
    """
    if not isinstance(data, Mapping):
        raise ConfigError(f"{cls.__name__} expects a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {item.name for item in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"unknown keys for {cls.__name__}: {unknown} (allowed: {sorted(known)})")
    values = {}
    for item in fields(cls):
        if item.name in data:
            values[item.name] = _check_type(data[item.name], hints[item.name], item.name)
        elif not _has_default(item):
            raise ConfigError(f"missing key '{item.name}' for {cls.__name__}")
    return cls(**values)


def _has_default(item: Any) -> bool:
    """Tell whether a dataclass field has a default value.

    Args:
        item: A ``dataclasses.Field``.

    Returns:
        True if the field can be omitted.
    """
    return item.default is not MISSING or item.default_factory is not MISSING


def read_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a YAML mapping (an empty file gives an empty mapping).

    Args:
        path: File to read; a relative path is anchored at the repository root.

    Returns:
        The mapping.

    Raises:
        ConfigError: If the file does not contain a mapping.
        FileNotFoundError: If the file does not exist.
    """
    resolved = resolve_repo_path(path)
    content = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ConfigError(f"{resolved}: expected a mapping at top level")
    return content


def load_config[ConfigT](
    cls: type[ConfigT],
    path: str | os.PathLike[str],
    overrides: Mapping[str, Any] | None = None,
) -> ConfigT:
    """Load a YAML file into a configuration dataclass, applying strict overrides.

    Args:
        cls: Frozen dataclass to build.
        path: YAML file; a relative path is anchored at the repository root.
        overrides: Values merged with :func:`merge_strict` before validation.

    Returns:
        The configuration instance.

    Raises:
        ConfigError: If the file or the overrides are invalid.
    """
    data = read_yaml(path)
    if overrides:
        data = merge_strict({**_defaults(cls), **data}, overrides)
    try:
        return from_dict(cls, data)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error


def _defaults(cls: type) -> dict[str, Any]:
    """Default values of a configuration dataclass, so overrides can target omitted keys.

    Args:
        cls: Configuration dataclass.

    Returns:
        Field name → default value, for fields that have one.
    """
    defaults = {}
    for item in fields(cls):
        if item.default is not MISSING:
            defaults[item.name] = item.default
        elif item.default_factory is not MISSING:
            defaults[item.name] = item.default_factory()
    return defaults


def _check_name_matches_file(name: str, path: Path) -> None:
    """Make sure a config's ``name`` equals its file name.

    Args:
        name: Value of the ``name`` key.
        path: Configuration file.

    Raises:
        ConfigError: If they differ.
    """
    if name != path.stem:
        raise ConfigError(f"{path}: name '{name}' must equal the file name '{path.stem}'")


def load_data_config(path: str | os.PathLike[str] = DATA_CONFIG_PATH) -> DataConfig:
    """Load ``configs/data.yaml``.

    Args:
        path: Data configuration file.

    Returns:
        The data configuration.
    """
    return load_config(DataConfig, path)


def load_model_config(
    name: str,
    overrides: Mapping[str, Any] | None = None,
    models_dir: str | os.PathLike[str] = MODELS_DIR,
) -> ModelConfig:
    """Load ``configs/models/<name>.yaml``.

    Args:
        name: Model name.
        overrides: Strict overrides, typically ``ExperimentConfig.overrides``.
        models_dir: Folder of the model configs.

    Returns:
        The model configuration.
    """
    path = Path(models_dir) / f"{name}{YAML_SUFFIX}"
    config = load_config(ModelConfig, path, overrides)
    _check_name_matches_file(config.name, path)
    return config


def load_experiment_config(
    name: str, experiments_dir: str | os.PathLike[str] = EXPERIMENTS_DIR
) -> ExperimentConfig:
    """Load ``configs/experiments/<name>.yaml``.

    Args:
        name: Experiment name.
        experiments_dir: Folder of the experiment configs.

    Returns:
        The experiment configuration.
    """
    path = Path(experiments_dir) / f"{name}{YAML_SUFFIX}"
    config = load_config(ExperimentConfig, path)
    _check_name_matches_file(config.name, path)
    return config


def config_to_dict(config: Any) -> dict[str, Any]:
    """Convert a configuration dataclass to plain Python types (tuples become lists).

    Args:
        config: Configuration dataclass instance.

    Returns:
        A JSON- and YAML-friendly dictionary.

    Raises:
        TypeError: If ``config`` is not a dataclass instance.
    """
    if not is_dataclass(config) or isinstance(config, type):
        raise TypeError(f"expected a dataclass instance, got {type(config).__name__}")
    return json.loads(json.dumps(asdict(config)))


def config_hash(config: Any) -> str:
    """Stable short hash of a configuration's content.

    The class name is included, so two configuration kinds with the same values differ.

    Args:
        config: Configuration dataclass instance.

    Returns:
        The first :data:`HASH_LENGTH` hexadecimal characters of the SHA-256.
    """
    payload = {"kind": type(config).__name__, "values": config_to_dict(config)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:HASH_LENGTH]


def save_config(config: Any, path: str | os.PathLike[str]) -> Path:
    """Write a configuration as YAML, atomically (e.g. the ``config.yaml`` of a run).

    Args:
        config: Configuration dataclass instance.
        path: Destination file.

    Returns:
        The destination path.
    """
    text = yaml.safe_dump(config_to_dict(config), sort_keys=True, allow_unicode=True)
    return atomic_write_text(path, text)


__all__ = [
    "ConfigError",
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "config_hash",
    "config_to_dict",
    "from_dict",
    "load_config",
    "load_data_config",
    "load_experiment_config",
    "load_model_config",
    "merge_strict",
    "read_yaml",
    "save_config",
]
