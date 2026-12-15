"""Configuration: YAML files loaded into frozen dataclasses, strict keys, stable hash.

Three kinds of files live in ``configs/`` (PROJECT_DEFINITION §4):

* ``configs/data.yaml`` → :class:`DataConfig` (shared data settings);
* ``configs/models/<name>.yaml`` → :class:`ModelConfig` (one per model, with its
  :class:`DataOptions`);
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


DEFAULT_DAILY_CLIP = {"dh": (0.0, 24.0), "u4": (0.0, 24.0), "u8": (0.0, 24.0), "u9": (0.0, 24.0)}
"""Daily rounding overshoots clipped to their range (D-clean-inputs, DEC-034)."""

DEFAULT_HOURLY_CLIP = {"h": (0.0, 1.0), "u8": (0.0, 1.0), "u9": (0.0, 1.0)}
"""Hourly rounding overshoots clipped to their range (D-clean-inputs, DEC-034)."""

DEFAULT_DAILY_MAX = {"par": 2500.0, "etpp": 15.0, "v": 15.0, "rg": 3600.0}
"""Daily values above these limits are impossible and become NaN (DEC-034)."""

DEFAULT_HOURLY_MAX = {"h": 1.0, "rr": 100.0, "rg": 400.0, "vt": 200.0}
"""Hourly values above these limits are impossible and become NaN (DEC-034)."""


class ConfigError(ValueError):
    """Raised for an invalid configuration file or override."""


@dataclass(frozen=True)
class DataConfig:
    """Shared data settings (``configs/data.yaml``), including the EDA cleaning rules.

    Attributes:
        raw_dir: Folder of the competition files, relative to the repository root.
        n_folds: Number of common cross-validation folds (``lw make-folds``).
        fold_seed: Seed of the station shuffle inside each climate group.
        holdout_years: Years held out by the spatio-temporal validation view.
        daily_clip: Daily variable → (low, high) range its values are clipped to.
        hourly_clip: Hourly variable → (low, high) range its values are clipped to.
        daily_max: Daily variable → largest possible value; above it the value becomes NaN.
        hourly_max: Hourly variable → largest possible value; above it the value becomes NaN.
        corrupt_min_variables: A station-day with impossible values in at least this many
            variables is corrupted: all its inputs become NaN and it is flagged.
        constant_run_days: Identical consecutive non-zero ``dh`` values that flag a stuck sensor.
        zero_run_days: Consecutive ``dh`` = 0 days that flag a dead sensor.
        rainy_day_min_rr: Civil-day rain (mm) from which ``dh`` = 0 flags a dead sensor.
        sum_mismatch_hours: |Σh − dh| (hours) above which a complete day is flagged.
    """

    raw_dir: str = "data/raw"
    n_folds: int = 5
    fold_seed: int = 0
    holdout_years: tuple[int, ...] = (2023, 2025)
    daily_clip: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: dict(DEFAULT_DAILY_CLIP)
    )
    hourly_clip: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: dict(DEFAULT_HOURLY_CLIP)
    )
    daily_max: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_DAILY_MAX))
    hourly_max: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HOURLY_MAX))
    corrupt_min_variables: int = 2
    constant_run_days: int = 7
    zero_run_days: int = 30
    rainy_day_min_rr: float = 5.0
    sum_mismatch_hours: float = 2.0


@dataclass(frozen=True)
class DataOptions:
    """Data preparation of one model, applied by the runner to every model (DEC-052).

    Attributes:
        regime: Post-2018 regime handling (DEC-040): ``"drop_pre"`` (b, default: targets before
            2018-07-01 hidden from training), ``"indicator"`` (a: ``post_2018`` input column, 1
            from 2018-07-01), ``"drop_2018"`` (c: 2018 targets hidden, ``post_2018`` = 1 from
            2019) or ``"none"`` (no correction, ablation only).
        drop_flagged: Hide the targets of sensor-failure days from training (DEC-037); False
            only for the ablation.
    """

    regime: str = "drop_pre"
    drop_flagged: bool = True


@dataclass(frozen=True)
class ModelConfig:
    """Configuration of one model (``configs/models/<name>.yaml``).

    Attributes:
        name: Registered model name; must equal the file name without extension.
        params: Model hyperparameters (model-specific; treat as read-only).
        flags: Boolean switches of candidate contributions, True when enabled.
        data: Data preparation applied by the runner (cleaning, flags, regime).
    """

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    flags: dict[str, bool] = field(default_factory=dict)
    data: DataOptions = field(default_factory=DataOptions)


@dataclass(frozen=True)
class TuneOptions:
    """Budget of ``lw tune`` (Optuna, DEC-048).

    Attributes:
        trials: Total number of trials of the study (a resumed study only runs the missing ones).
        timeout_minutes: Stop starting new trials after this time; 0 means no limit.
        prune: Stop unpromising trials after a fold (median pruner).
        seed: Seed of the TPE sampler.
    """

    trials: int = 30
    timeout_minutes: float = 0.0
    prune: bool = True
    seed: int = 0


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration of one experiment (``configs/experiments/<name>.yaml``).

    Attributes:
        name: Experiment name; must equal the file name without extension.
        model: Name of the model config to run (``configs/models/<model>.yaml``).
        seeds: Seeds to run, one run folder per seed.
        view: Validation view, ``"spatial"`` (primary) or ``"spatiotemporal"``.
        train_station_fraction: Share of each fold's training stations to keep (1.0 = all).
            The subset is stratified by climate group and drawn from the fold seed and the fold
            index only, so every model and seed of a comparison train on the same stations.
        overrides: Values merged into the model config (only existing keys may change).
        search: Search space of ``lw tune``: dotted model-config path (``params.…``) →
            ``{type: float | int | categorical, low, high, log, choices}``.
        tune: Budget of ``lw tune``.
    """

    name: str
    model: str
    seeds: tuple[int, ...] = (0,)
    view: str = "spatial"
    train_station_fraction: float = 1.0
    overrides: dict[str, Any] = field(default_factory=dict)
    search: dict[str, dict[str, Any]] = field(default_factory=dict)
    tune: TuneOptions = field(default_factory=TuneOptions)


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
    ``dict[str, X]``, ``tuple[X, ...]`` (YAML lists become tuples) and nested configuration
    dataclasses (built with :func:`from_dict`, missing keys taking their defaults).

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
    if _is_config_class(expected):
        if isinstance(value, expected):
            return value
        try:
            return from_dict(expected, value)
        except ConfigError as error:
            raise ConfigError(f"'{path}': {error}") from error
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


def _is_config_class(annotation: Any) -> bool:
    """Tell whether an annotation is a nested configuration dataclass.

    Args:
        annotation: Field annotation.

    Returns:
        True for a dataclass type.
    """
    return isinstance(annotation, type) and is_dataclass(annotation)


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
        data = merge_strict(_with_defaults(cls, data), overrides)
    try:
        return from_dict(cls, data)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error


def _with_defaults(cls: type, data: Mapping[str, Any]) -> dict[str, Any]:
    """Complete a mapping with the defaults of a configuration dataclass, recursively.

    Overrides may then target keys omitted in the file, including inside nested sections
    (e.g. ``data.regime`` of a model whose file has no ``data`` section).

    Args:
        cls: Configuration dataclass.
        data: Values read from YAML.

    Returns:
        A new mapping; nested configuration sections are plain mappings.
    """
    hints = typing.get_type_hints(cls)
    completed = dict(data)
    for item in fields(cls):
        nested = hints[item.name]
        if item.name in completed:
            if _is_config_class(nested) and isinstance(completed[item.name], Mapping):
                completed[item.name] = _with_defaults(nested, completed[item.name])
        elif _is_config_class(nested):
            completed[item.name] = _with_defaults(nested, {})
        elif item.default is not MISSING:
            completed[item.name] = item.default
        elif item.default_factory is not MISSING:
            completed[item.name] = item.default_factory()
    return completed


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
    "DataOptions",
    "ExperimentConfig",
    "ModelConfig",
    "TuneOptions",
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
